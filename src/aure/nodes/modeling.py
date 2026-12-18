"""
MODELING node: Build refl1d model from features and sample description.

This node combines:
- Extracted physics features (Qc, thicknesses, roughness)
- Parsed sample description (materials, structure)
- Domain knowledge (SLD values, typical ranges)

To generate a refl1d model script with appropriate parameter bounds.

When called after evaluation (refinement loop), it uses the LLM to
regenerate the complete model script based on evaluation feedback.
"""

import copy
import logging
import re
from datetime import datetime, timezone
from typing import Dict, Any, List

from langchain_core.messages import HumanMessage

from ..state import ReflectivityState, Message, LLMCallRecord
from ..llm import llm_available, get_llm, invoke_with_timeout, prompt_messages
from ..config import format_user_constraints
from ..skills import SkillRegistry, load_skill_context
from .hypotheses import merge_structural_hypotheses
from .model_builder import PINNABLE, is_pinned
from .prompts import format_model_refinement_prompt

logger = logging.getLogger(__name__)

#: Silicon's neutron SLD, in 1e-6 A^-2. The default substrate when a
#: description names none. `periodictable` computes 2.0737 from Si at
#: 2.33 g/cm^3; it is a constant of nature, not something to look up per run.
_SILICON_SLD = 2.07

#: Seed and bounds for a layer whose SLD nothing supplied — no value in the
#: parse, and no range either.
#:
#: Neutron SLDs of the materials reflectometry actually measures are
#: **bimodal**: protiated organics cluster near 0.4 (measured range -0.6 to
#: 2.4 over 18 common species) and their deuterated counterparts near 5.5
#: (3.1 to 7.1), because full deuteration adds the hydrogen number density
#: times 1.041 — 5 to 8 for anything organic. Nothing real sits in the middle.
#:
#: So the usual "seed +/- 2.5" window is the one thing that must not be applied
#: here. Around a mid-gap seed of 2.0 it gives (-0.5, 4.5), which excludes the
#: entire deuterated half of the distribution — and a layer fenced into the
#: wrong half cannot be recovered by fitting, because the bound, not the data,
#: is what holds it. The span below covers both clusters and lets the optimizer
#: choose. Wide bounds cost iterations; a wrong bound costs the answer.
_UNKNOWN_SLD_SEED = 2.0
_UNKNOWN_SLD_RANGE = (-0.6, 7.5)


def _strip_dataset_arrays(model: dict) -> dict:
    """Deepcopy *model* with bulky per-state Q/R/dR arrays removed.

    Intake enriches each state's ``data_files`` with the loaded ``Q``/``R``/
    ``dR`` arrays. Those belong in the working ``current_model`` but would
    needlessly bloat any snapshot that is only used as a structural reference
    (the intake ``baseline_model``). File path / label / theta metadata is kept.
    """
    slim = copy.deepcopy(model)
    for st in slim.get("states") or []:
        for ds in st.get("data_files") or []:
            for key in ("Q", "R", "dR"):
                ds.pop(key, None)
    return slim


def _single_state_structure(states_in: list) -> dict:
    """The ``layers`` / ``substrate`` a *single* state declares, else ``{}``.

    A state's own ``layers`` / ``substrate`` override the model-level template
    so that states can differ. With one state there is nothing to differ from:
    its declared structure *is* the model's structure, and
    :func:`_build_initial_model` builds the model from it — verbatim, so a
    declared pin is not widened by the defaults applied to a parsed stack.

    Presence tests mirror
    :func:`~aure.nodes.model_builder._state_overrides`, which is what honours
    the same keys when there are two states or more.
    """
    if len(states_in) != 1:
        return {}
    only = states_in[0]
    declared: dict = {}
    if only.get("layers") is not None:
        declared["layers"] = copy.deepcopy(only["layers"])
    if only.get("substrate"):
        declared["substrate"] = copy.deepcopy(only["substrate"])
    return declared


def _fold_single_state(model: dict) -> None:
    """Keep a single-state model reading as one description, in place.

    The state builder gives a state's own fields precedence over the model's,
    which is what lets several states differ. With one state the model-level
    fields are then a second description of the same sample, and the one the
    builder does not read is the one the report, the evaluator and the refine
    LLM look at first. So, for exactly one state:

    * **structure** (``layers`` / ``substrate``) lives on the model only. A
      copy on the state — declared in the setup, or written there by the
      refine LLM — is moved up and replaces the model's;
    * **measurement overrides** (``ambient`` / ``intensity`` /
      ``back_reflection``) stay on the state, which is what keeps a declared
      value out of the refine LLM's reach, and the model-level fields are
      rewritten to the values those overrides produce.

    No-op for any other number of states.
    """
    from .model_builder import _state_overrides

    states = model.get("states") or []
    if len(states) != 1 or not isinstance(states[0], dict):
        return
    only = states[0]

    layers = only.pop("layers", None)
    if layers is not None:
        model["layers"] = layers
    substrate = only.pop("substrate", None)
    if substrate:
        model["substrate"] = substrate

    effective = _state_overrides(model, only)
    if only.get("ambient"):
        model["ambient"] = effective["ambient"]
    if "back_reflection" in only:
        model["back_reflection"] = effective["back_reflection"]
    spec = only.get("intensity")
    if spec:
        # The model-level block is spelled value/min/max/fixed; a state's may
        # use the setup file's `init`.
        model["intensity"] = {
            "value": spec.get("value", spec.get("init", 1.0)),
            "min": spec.get("min", 0.7),
            "max": spec.get("max", 1.1),
            "fixed": bool(spec.get("fixed", False)),
        }


def _restore_baseline_pins(baseline: dict | None, model: dict) -> list[str]:
    """Put back every parameter the baseline model holds constant, in place.

    The refine LLM re-emits the whole model, and it is told to widen what
    sits on its bounds. A pin survives that only if the LLM copies it, and a
    constant the user stated ("the copper is bulk copper, fix it") must not
    depend on a copy. So what the *baseline* holds — the model built from the
    description or the setup, before any refinement — is re-applied after each
    one: value, window and flag, wherever a layer of the same name still
    exists (and for the ambient, while it is the same material). A layer the
    refinement renamed or removed is a different layer, and is left alone.

    Only the baseline's pins are sticky. One the LLM adds later is its own
    judgement and it may take it back.

    Returns a label for each pin that had to be restored.
    """
    if not isinstance(baseline, dict):
        return []
    restored: list[str] = []

    def _restore(src: dict, dst: dict, key: str, label: str) -> None:
        if not is_pinned(src, key):
            return
        keys = (key, *PINNABLE[key])
        # A held roughness and a roughness_tie contradict each other, and the
        # builder lets the held value win — so a tie the refinement added to
        # it is dropped here rather than warned about on every build.
        tied = key == "roughness" and "roughness_tie" in dst
        if all(dst.get(k) == src.get(k) for k in keys) and not tied:
            return
        for k in keys:
            if k in src:
                dst[k] = src[k]
            else:
                dst.pop(k, None)
        if tied:
            del dst["roughness_tie"]
        restored.append(label)

    def _restore_layers(src_layers, dst_layers, where: str = "") -> None:
        by_name = {
            ly.get("name"): ly for ly in src_layers or [] if isinstance(ly, dict)
        }
        for layer in dst_layers or []:
            src = by_name.get(layer.get("name")) if isinstance(layer, dict) else None
            if src is None:
                continue
            for key in PINNABLE:
                _restore(src, layer, key, f"{where}{layer['name']} {key}")

    _restore_layers(baseline.get("layers"), model.get("layers"))

    base_ambient = baseline.get("ambient") or {}
    ambient = model.get("ambient") or {}
    if base_ambient.get("name") and base_ambient.get("name") == ambient.get("name"):
        _restore(base_ambient, ambient, "sld", f"{ambient['name']} sld")

    base_substrate = baseline.get("substrate") or {}
    substrate = model.get("substrate") or {}
    if base_substrate.get("name") and base_substrate.get("name") == substrate.get(
        "name"
    ):
        _restore(
            base_substrate, substrate, "roughness", f"{substrate['name']} roughness"
        )

    # A state's own stack (several states only; one state's lives on the model).
    base_states = {
        st.get("name"): st
        for st in baseline.get("states") or []
        if isinstance(st, dict)
    }
    for st in model.get("states") or []:
        src = base_states.get(st.get("name")) if isinstance(st, dict) else None
        if src and src.get("layers") and st.get("layers"):
            _restore_layers(src["layers"], st["layers"], where=f"[{st['name']}] ")

    return restored


def _ties_without_declared_structure(
    states_in: list, user_config: dict, model_def: dict, *, declared: bool
) -> str:
    """Warning text when hand-written cross-state ties rest on a parsed stack.

    A tie names a layer, and with no state declaring its own ``layers`` the
    only layers there are come from the intake parse of the description: names
    that vary run to run, and one stack every state starts from, so states
    that differ in structure are not told apart. Ties are meant for a known
    structure. Returns ``""`` when there is nothing to say: fewer than two
    states, no tie spec in the user config, or a state that declares its
    ``layers`` (*declared*, read before the per-state extraction adds any).
    """
    from .model_builder import _valid_layer_names

    specs = list(user_config.get("shared_parameters") or []) + list(
        user_config.get("unshared_parameters") or []
    )
    if len(states_in) < 2 or not specs or declared:
        return ""
    parsed = [
        layer["name"]
        for layer in model_def.get("layers") or []
        if isinstance(layer, dict) and layer.get("name")
    ]
    known = _valid_layer_names(model_def)
    unmatched = [spec for spec in specs if str(spec).split(".", 1)[0] not in known]
    text = (
        f"Cross-state ties are set ({', '.join(map(str, specs))}) but no state "
        f"declares its own `layers`, so they are applied to the stack parsed from "
        f"the sample description: {', '.join(parsed) or '(no layers)'}. Those "
        f"names can change from run to run, and every state starts from that one "
        f"stack, so states that differ in structure are not told apart. Ties are "
        f"reliable on a known structure: declare each state's `layers` in the setup."
    )
    if unmatched:
        text += (
            f" Not applied — no layer of that name in the parsed stack: "
            f"{', '.join(map(str, unmatched))}."
        )
    return text


def _attach_state_metadata(
    model_def: dict,
    state: "ReflectivityState",
    *,
    user_config_wins: bool = True,
) -> None:
    """Attach the run's states to *model_def* in place.

    Pulls the ``states`` list from the workflow state (populated by intake)
    and attaches it to ``model_def['states']``, for one state as for several:
    the state builder is the only code that reads a state's ``ambient`` /
    ``intensity`` / ``back_reflection`` overrides and its nuisance parameters,
    so a model without its state is a model those were dropped from. No-op
    when there are no states at all.

    **Several states** also get the tie spec (``shared_parameters`` /
    ``unshared_parameters``), taken from the user config and validated against
    the structural layer names. Raises ``ValueError`` when validation fails.

    **One state** has nothing to tie. It is attached without its dataset
    arrays (the model is serialized into every refinement prompt and
    checkpoint, and the builder reads the files), and folded by
    :func:`_fold_single_state` so the model reads as one description.
    """
    states_in = state.get("states") or []
    if not states_in:
        return

    model_def["states"] = copy.deepcopy(states_in)

    # Cross-state ties only apply to genuine multi-state co-refinement.
    if len(states_in) < 2:
        for ds in model_def["states"][0].get("data_files") or []:
            for key in ("Q", "R", "dR"):
                ds.pop(key, None)
        _fold_single_state(model_def)
        return

    user_config = state.get("user_config") or {}
    cfg_shared = user_config.get("shared_parameters") or []
    cfg_unshared = user_config.get("unshared_parameters") or []
    if cfg_shared and cfg_unshared:
        raise ValueError(
            "shared_parameters and unshared_parameters are mutually exclusive"
        )

    # Identity (orthogonal to ties): whether the co-refined states are distinct
    # physical samples. Default False (same sample under several conditions);
    # threaded downstream into run_info so the data-assembler assigns one shared
    # sample_id (default) or a distinct one per state.
    if "distinct_sample" in user_config:
        model_def["distinct_sample"] = bool(user_config["distinct_sample"])

    # Config wins: any user-supplied tie set is copied verbatim, even if the
    # LLM proposed a different one.
    if user_config_wins and cfg_shared:
        model_def["shared_parameters"] = list(cfg_shared)
        model_def["unshared_parameters"] = []
        logger.info(
            "[MODELING] Using user-config shared_parameters (%d entries); "
            "LLM proposal (if any) ignored",
            len(cfg_shared),
        )
    elif user_config_wins and cfg_unshared:
        model_def["shared_parameters"] = []
        model_def["unshared_parameters"] = list(cfg_unshared)
        logger.info(
            "[MODELING] Using user-config unshared_parameters (%d entries); "
            "LLM proposal (if any) ignored",
            len(cfg_unshared),
        )
    else:
        model_def.setdefault("shared_parameters", [])
        model_def.setdefault("unshared_parameters", [])

    # Surface validation errors early. On the INITIAL build a tie that names a
    # layer absent from every state is a genuine mistake (typo) and must raise;
    # stale ties from a structural edit are pruned on refine (see _refine_model),
    # not here.
    from .model_builder import _resolve_tied_set, check_state_ties

    _resolve_tied_set(model_def)
    # ...and so is one tied parameter held at two different values.
    check_state_ties(model_def)


def modeling_node(state: ReflectivityState) -> Dict[str, Any]:
    """
    Build or refine a refl1d model.

    On first call: builds an initial model from features and sample description.
    On subsequent calls (after evaluation): uses LLM to regenerate the model
    based on fit results and evaluation feedback.

    Args:
        state: Current workflow state

    Returns:
        State updates including model script
    """
    # Check if this is a refinement iteration (fit results already exist)
    fit_results = state.get("fit_results", [])
    current_model = state.get("current_model")

    if fit_results and current_model:
        return _refine_model(state)

    return _build_initial_model(state)


def _refine_model(state: ReflectivityState) -> Dict[str, Any]:
    """
    Refine an existing model using LLM based on evaluation feedback.

    The LLM receives the current ModelDefinition JSON, fit parameters,
    issues, and suggestions, and returns an improved ModelDefinition JSON.
    Falls back to the legacy script-based prompt if the model is a string.
    """
    updates = {
        "current_node": "modeling",
        "messages": [],
        "model_history": [],
        "llm_calls": [],
    }

    iteration = state.get("iteration", 0)
    logger.info(
        f"[MODELING] Refinement iteration {iteration} - regenerating model with LLM"
    )

    fit_results = state.get("fit_results", [])
    latest_fit = fit_results[-1]
    current_model = state.get("current_model", {})

    issues = latest_fit.get("issues", [])
    suggestions = latest_fit.get("suggestions", [])
    logger.info(f"[MODELING] Issues to address: {issues}")
    logger.info(f"[MODELING] Suggestions: {suggestions}")

    if not llm_available():
        updates["error"] = (
            "LLM is required for model refinement. Please configure LLM_PROVIDER."
        )
        return updates

    # Legacy path: if current_model is a script string, use old prompt
    if isinstance(current_model, str):
        return _refine_model_legacy(state)

    try:
        from .prompts import format_model_refinement_prompt_json
        import copy

        user_constraints = format_user_constraints(state.get("user_config"))
        user_feedback = state.get("pending_user_feedback")
        # Tie specs dropped automatically because their layer is gone; those
        # need no explanation from the model (see below).
        pruned_specs: list[str] = []

        # Load skill context
        registry = SkillRegistry()
        active_skills = state.get("active_skills", [])
        skill_context = load_skill_context(active_skills, registry)

        # Update the definition with latest fitted values before sending to LLM
        model_for_llm = copy.deepcopy(current_model)
        fitted = latest_fit.get("parameters", {})
        if fitted:
            _apply_fitted_values_to_definition(model_for_llm, fitted)

        # Pull structural-hypothesis signals from evaluation output
        hypotheses_in = state.get("structural_hypotheses", []) or []
        # analysis = latest_fit  # issues/suggestions already live here
        # The evaluation node stores next_action/proposed_hypothesis_id on
        # its analysis dict, which is merged back into the fit result via
        # latest_fit["issues"] etc. Those two fields live alongside.
        next_action = latest_fit.get("next_action")
        proposed_hid = latest_fit.get("proposed_hypothesis_id")

        prompt = format_model_refinement_prompt_json(
            current_model=model_for_llm,
            sample_description=state.get("sample_description", ""),
            fit_result=latest_fit,
            features=state.get("extracted_features") or {},
            user_constraints=user_constraints,
            user_feedback=user_feedback,
            skill_context=skill_context,
            structural_hypotheses=hypotheses_in,
            next_action=next_action,
            proposed_hypothesis_id=proposed_hid,
            baseline_model=state.get("baseline_model"),
        )
        # Clear feedback after consumption
        if user_feedback:
            updates["pending_user_feedback"] = None

        llm = get_llm()
        response = invoke_with_timeout(llm, prompt_messages(prompt, skill_context))
        raw = response.content.strip()

        # Strip markdown fences if present
        raw = _strip_code_fences(raw)

        # Parse JSON response
        new_model = _parse_model_json(raw)

        if new_model is None:
            logger.warning(
                "[MODELING] LLM returned invalid JSON, falling back to widened bounds"
            )
            new_model = _widen_all_bounds_json(current_model)
            updates["llm_calls"].append(
                LLMCallRecord(
                    node="modeling",
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    success=True,
                    used_fallback=True,
                    fallback_reason="LLM output failed JSON validation; fell back to widened bounds",
                    error=None,
                )
            )
        else:
            # Ensure immutable fields are preserved
            new_model["data_file"] = current_model.get("data_file", "")
            new_model["back_reflection"] = current_model.get("back_reflection", False)
            new_model["dq_is_fwhm"] = current_model.get("dq_is_fwhm", True)
            # Carry over probe-level params if LLM omitted them
            if "sample_broadening" not in new_model:
                new_model["sample_broadening"] = current_model.get(
                    "sample_broadening", {"enabled": False, "min": 0.0, "max": 0.5}
                )
            if "theta_offset" not in new_model:
                new_model["theta_offset"] = current_model.get(
                    "theta_offset", {"enabled": False, "min": -0.02, "max": 0.02}
                )
            if "background" not in new_model and current_model.get("background"):
                new_model["background"] = current_model["background"]
            # A reparametrization is the user's/analysis's structural decision,
            # not a per-iteration one. The refine LLM re-emits the whole model
            # Multi-state co-refinement: carry over states + tie spec from
            # the previous model when the LLM omitted them. If the user
            # supplied ties in the config they win, regardless of the LLM.
            prev_states = current_model.get("states") or []
            if prev_states:
                # Always start from the carried-over states so the runtime
                # metadata intake attached (data files, ambient, intensity,
                # back_reflection) survives. The refine LLM may only edit a
                # state's STRUCTURE (its own `layers`/`substrate`, for
                # "sample != structure" cases like "the H2O state has no
                # oxide"); merge just those keys by state name so a lossy
                # re-emission of the states array can't drop the metadata.
                # Deepcopy so later in-place edits don't reach back into
                # best_model.states through shared refs.
                carried = copy.deepcopy(prev_states)
                llm_states = new_model.get("states") or []
                if llm_states:
                    by_name = {s.get("name"): s for s in carried}
                    for ls in llm_states:
                        tgt = by_name.get(ls.get("name"))
                        if tgt is None:
                            continue
                        for key in ("layers", "substrate"):
                            if ls.get(key):
                                tgt[key] = copy.deepcopy(ls[key])
                new_model["states"] = carried
                if len(carried) == 1:
                    # One state: there is nothing to tie, and the model must
                    # keep reading as one description — structure the LLM put
                    # on the state moves up, and the model-level measurement
                    # fields follow the state's overrides, which the LLM
                    # cannot edit.
                    for key in ("shared_parameters", "unshared_parameters"):
                        new_model.pop(key, None)
                    _fold_single_state(new_model)

                user_config = state.get("user_config") or {}
                # Identity flag is carried over (config wins, else previous).
                if "distinct_sample" in user_config:
                    new_model["distinct_sample"] = bool(user_config["distinct_sample"])
                elif "distinct_sample" in current_model:
                    new_model["distinct_sample"] = current_model["distinct_sample"]
                cfg_shared = user_config.get("shared_parameters") or []
                cfg_unshared = user_config.get("unshared_parameters") or []
                if cfg_shared:
                    new_model["shared_parameters"] = list(cfg_shared)
                    new_model["unshared_parameters"] = []
                elif cfg_unshared:
                    new_model["unshared_parameters"] = list(cfg_unshared)
                    new_model["shared_parameters"] = []
                else:
                    # No config override: if LLM omitted ties, carry over the
                    # previous spec verbatim. Otherwise validate; on invalid
                    # layer references fall back to previous (logged).
                    llm_provided_ties = (
                        "shared_parameters" in new_model
                        or "unshared_parameters" in new_model
                    )
                    if not llm_provided_ties:
                        new_model["shared_parameters"] = list(
                            current_model.get("shared_parameters") or []
                        )
                        new_model["unshared_parameters"] = list(
                            current_model.get("unshared_parameters") or []
                        )
                    else:
                        from .model_builder import _resolve_tied_set

                        try:
                            _resolve_tied_set(new_model)
                        except ValueError as exc:
                            logger.warning(
                                "[MODELING] LLM-proposed tie spec invalid (%s); "
                                "carrying previous shared_parameters",
                                exc,
                            )
                            new_model["shared_parameters"] = list(
                                current_model.get("shared_parameters") or []
                            )
                            new_model["unshared_parameters"] = list(
                                current_model.get("unshared_parameters") or []
                            )

                # Reconcile ties with the (possibly edited) structure: drop any
                # tie whose layer no longer exists, so a structural change (e.g.
                # the LLM removing a layer) can never carry a dangling reference
                # into the fit — which previously aborted the refit.
                from .model_builder import prune_tie_specs

                dropped = prune_tie_specs(new_model)
                if dropped:
                    pruned_specs = list(dropped)
                    logger.info(
                        "[MODELING] Dropped tie spec(s) for removed layer(s): %s",
                        dropped,
                    )
            elif new_model.get("states"):
                # The files a run fits are set when it starts. States the refine
                # LLM adds to a model that had none name data the run was never
                # given, by paths the LLM wrote; their tie spec goes with them.
                for key in ("states", "shared_parameters", "unshared_parameters"):
                    new_model.pop(key, None)
                logger.warning(
                    "[MODELING] Refinement proposed states for a run set up with "
                    "none; ignored: the files a run fits are set when it starts"
                )

            updates["llm_calls"].append(
                LLMCallRecord(
                    node="modeling",
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    success=True,
                    used_fallback=False,
                    fallback_reason=None,
                    error=None,
                )
            )

        # What the baseline holds constant stays held, whatever came back.
        restored_pins = _restore_baseline_pins(state.get("baseline_model"), new_model)
        if restored_pins:
            logger.info(
                "[MODELING] Kept fixed as declared (the refinement changed or "
                "released them): %s",
                ", ".join(restored_pins),
            )

        updates["current_model"] = new_model
        updates["model_history"] = [
            {
                "iteration": iteration,
                "description": f"Refined model (iteration {iteration})",
                "refinement_issues": issues,
                "refinement_suggestions": suggestions,
                "definition": new_model,
            }
        ]

        # Extract the updated structural-hypothesis list from the LLM response
        # (optional top-level field).
        hypotheses_out = new_model.pop("structural_hypotheses", None)
        if (
            hypotheses_out is None
            and proposed_hid is not None
            and next_action == "structural_change"
        ):
            # LLM didn't echo the list but we expected it to realize a
            # hypothesis — mark that (still-pending) hypothesis as `tried`
            # ourselves so the next evaluation turn can reason about it.
            current = next(
                (h for h in hypotheses_in if h.get("id") == proposed_hid), None
            )
            if current is not None and current.get("status") == "pending":
                hypotheses_out = [
                    {
                        "id": proposed_hid,
                        "status": "tried",
                        "tried_in_iteration": iteration,
                    }
                ]
        if hypotheses_out is not None:
            # Guarded merge: the modeling node may only update the STATUS of
            # existing hypotheses. It can never add, drop, or rename entries —
            # those are the responsibility of intake and evaluation. A
            # misbehaving LLM that fabricates entries has them dropped + logged.
            updates["structural_hypotheses"] = merge_structural_hypotheses(
                prior=hypotheses_in,
                llm_returned=hypotheses_out,
                allow_new=False,
                current_iteration=iteration,
            )

        # The tie/scope rationale describes THIS edit only, so it is popped
        # into the transcript rather than persisted on the model, where a later
        # iteration would inherit a stale explanation.
        tie_rationale = str(new_model.pop("tie_rationale", "") or "").strip()

        # Format explanation message
        changes = _summarize_definition_changes(current_model, new_model)
        if restored_pins:
            changes.append(
                "Kept fixed as declared in the sample description or setup: "
                + ", ".join(restored_pins)
                + ". To release one, change the declaration and re-analyse."
            )
        if pruned_specs:
            changes.append(
                "Dropped tie spec(s) for removed layer(s): "
                + ", ".join(sorted(pruned_specs))
            )
        # A tie the pruner removed is already accounted for; anything else that
        # moved is a judgement the model made and owes a reason for.
        tie_moved: set = set()
        for key in ("shared_parameters", "unshared_parameters"):
            tie_moved |= set(current_model.get(key) or []) ^ set(
                new_model.get(key) or []
            )
        tie_changed = bool(tie_moved - set(pruned_specs))
        if tie_rationale:
            changes.append(f"Tie/scope rationale: {tie_rationale}")
        elif tie_changed:
            # The decision stands (the LLM may edit ties when the user has not
            # pinned them) but it is unexplained; say so in the transcript
            # rather than letting it pass silently.
            logger.warning(
                "[MODELING] Cross-state tie spec changed without a tie_rationale"
            )
            changes.append(
                "Tie/scope rationale: (none given by the model — tie change "
                "unexplained; review before trusting the shared parameters)"
            )
        updates["messages"] = [
            Message(
                role="assistant",
                content=_format_refinement_explanation(
                    changes, issues, suggestions, iteration=iteration
                ),
                timestamp=None,
            )
        ]

    except Exception as e:
        error_msg = str(e).lower()
        if (
            "quota" in error_msg
            or "rate" in error_msg
            or "limit" in error_msg
            or "429" in str(e)
        ):
            updates["error"] = (
                "LLM quota/rate limit exceeded. Please wait or switch provider."
            )
        else:
            updates["error"] = f"Model refinement failed: {str(e)[:200]}"
        logger.error(f"[MODELING] LLM refinement error: {e}")
        updates["llm_calls"].append(
            LLMCallRecord(
                node="modeling",
                timestamp=datetime.now(timezone.utc).isoformat(),
                success=False,
                used_fallback=False,
                fallback_reason=None,
                error=str(e)[:200],
            )
        )

    return updates


def _refine_model_legacy(state: ReflectivityState) -> Dict[str, Any]:
    """Legacy refinement path for script-string models."""
    updates = {
        "current_node": "modeling",
        "messages": [],
        "model_history": [],
        "llm_calls": [],
    }

    iteration = state.get("iteration", 0)
    fit_results = state.get("fit_results", [])
    latest_fit = fit_results[-1]
    current_model = state.get("current_model", "")
    issues = latest_fit.get("issues", [])
    suggestions = latest_fit.get("suggestions", [])

    try:
        user_constraints = format_user_constraints(state.get("user_config"))
        user_feedback = state.get("pending_user_feedback")
        prompt = format_model_refinement_prompt(
            current_model=current_model,
            sample_description=state.get("sample_description", ""),
            fit_result=latest_fit,
            features=state.get("extracted_features") or {},
            user_constraints=user_constraints,
            user_feedback=user_feedback,
        )
        if user_feedback:
            updates["pending_user_feedback"] = None

        llm = get_llm()
        response = invoke_with_timeout(llm, [HumanMessage(content=prompt)])
        new_model = response.content.strip()
        new_model = _strip_code_fences(new_model)
        new_model = _fix_sld_attr_access(new_model)

        if not _validate_model_script(new_model):
            new_model = _widen_all_bounds(current_model)
            updates["llm_calls"].append(
                LLMCallRecord(
                    node="modeling",
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    success=True,
                    used_fallback=True,
                    fallback_reason="LLM output failed validation; fell back to widened bounds",
                    error=None,
                )
            )
        else:
            updates["llm_calls"].append(
                LLMCallRecord(
                    node="modeling",
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    success=True,
                    used_fallback=False,
                    fallback_reason=None,
                    error=None,
                )
            )

        updates["current_model"] = new_model
        updates["model_history"] = [
            {
                "iteration": iteration,
                "description": f"Refined model (iteration {iteration})",
                "refinement_issues": issues,
                "refinement_suggestions": suggestions,
                "script": new_model,
            }
        ]

        changes = _summarize_model_changes(current_model, new_model)
        updates["messages"] = [
            Message(
                role="assistant",
                content=_format_refinement_explanation(changes, issues, suggestions),
                timestamp=None,
            )
        ]

    except Exception as e:
        error_msg = str(e).lower()
        if (
            "quota" in error_msg
            or "rate" in error_msg
            or "limit" in error_msg
            or "429" in str(e)
        ):
            updates["error"] = (
                "LLM quota/rate limit exceeded. Please wait or switch provider."
            )
        else:
            updates["error"] = f"Model refinement failed: {str(e)[:200]}"
        logger.error(f"[MODELING] LLM refinement error: {e}")
        updates["llm_calls"].append(
            LLMCallRecord(
                node="modeling",
                timestamp=datetime.now(timezone.utc).isoformat(),
                success=False,
                used_fallback=False,
                fallback_reason=None,
                error=str(e)[:200],
            )
        )

    return updates


def _extract_cross_state_unshared(sample_description: str, model_def: dict):
    """Derive per-state (unshared) structural parameters from the NL description.

    For a multi-state co-refinement, structural parameters are tied across states
    by default. When the description says some should vary per state but no
    structured tie config was supplied, ask the LLM to map that wording onto the
    tieable ``"<layer>.<attr>"`` names. Returns a validated subset of those names,
    or ``None`` when the LLM is unavailable / nothing was called out / on any
    error (callers then fall back to the default tied set). Never raises.
    """
    if not sample_description or not llm_available():
        return None
    from .model_builder import _resolve_tied_set
    from .prompts import format_cross_state_ties_prompt

    try:
        default_pairs = _resolve_tied_set(
            {**model_def, "shared_parameters": [], "unshared_parameters": []}
        )
    except Exception:
        return None
    tieable = [f"{layer}.{attr}" for (layer, attr) in default_pairs]
    if not tieable:
        return None

    try:
        import json

        prompt = format_cross_state_ties_prompt(sample_description, tieable)
        response = invoke_with_timeout(get_llm(), [HumanMessage(content=prompt)])
        data = json.loads(_strip_code_fences(response.content.strip()))
        proposed = data.get("unshared_parameters") or []
        tieable_set = set(tieable)
        unshared = [p for p in proposed if isinstance(p, str) and p in tieable_set]
        if unshared:
            logger.info(
                "[MODELING] Derived unshared parameters from description: %s", unshared
            )
        return unshared or None
    except Exception as exc:  # graceful: fall back to default tying
        logger.warning("[MODELING] cross-state tie extraction failed: %s", exc)
        return None


def _extract_per_state_structure(
    sample_description: str, model_def: dict, states_in: list
) -> None:
    """Derive per-state STRUCTURE differences from the NL description, in place.

    For a multi-state co-refinement (sample ≠ structure), ask the LLM which
    template layers each state OMITS and set that state's ``layers`` to the
    template minus those — so a layer can be present in some states and absent in
    others. Validated against the template layer names. No-op without an LLM /
    when nothing is called out / on error (states keep the shared template).
    Never raises.
    """
    if not sample_description or not llm_available():
        return
    template = model_def.get("layers") or []
    template_names = [
        layer.get("name")
        for layer in template
        if isinstance(layer, dict) and layer.get("name")
    ]
    state_names = [st.get("name") for st in states_in if st.get("name")]
    if not template_names or not state_names:
        return

    from .prompts import format_per_state_structure_prompt

    try:
        import json

        prompt = format_per_state_structure_prompt(
            sample_description, state_names, template_names
        )
        response = invoke_with_timeout(get_llm(), [HumanMessage(content=prompt)])
        per_state = (
            json.loads(_strip_code_fences(response.content.strip())).get(
                "per_state_absent"
            )
            or {}
        )
    except Exception as exc:  # graceful: keep the shared template
        logger.warning("[MODELING] per-state structure extraction failed: %s", exc)
        return

    by_lower = {n.lower(): n for n in template_names}
    for st in states_in:
        absent = per_state.get(st.get("name")) or []
        remove = {
            by_lower[a.lower()]
            for a in absent
            if isinstance(a, str) and a.lower() in by_lower
        }
        if remove:
            st["layers"] = [
                layer for layer in template if layer.get("name") not in remove
            ]
            logger.info(
                "[MODELING] State %r omits layer(s) %s (per-state structure)",
                st.get("name"),
                sorted(remove),
            )


def _build_initial_model(state: ReflectivityState) -> Dict[str, Any]:
    """
    Build the initial refl1d model from features and sample description.
    """
    updates = {
        "current_node": "modeling",
        "messages": [],
        "model_history": [],
    }

    features = state.get("extracted_features") or {}
    parsed = state.get("parsed_sample") or {}

    # ========== Determine Model Structure ==========
    # Combine information from description and features
    substrate = _get_substrate(parsed, features)
    ambient = _get_ambient(parsed)
    layers = _build_layers(parsed, features)
    renamed = _dedupe_layer_names(layers)
    if renamed:
        logger.info("[MODELING] Repeated layer names made unique: %s", renamed)
        updates["messages"].append(
            Message(
                role="system",
                content=(
                    "The description names a layer more than once. Parameters "
                    "are named after their layer, so each needs its own name: "
                    + ", ".join(renamed)
                    + "."
                ),
                timestamp=None,
            )
        )

    # A single state's declared structure is the model's structure, verbatim:
    # it replaces what was parsed from the description rather than passing
    # through `_build_layers`, which would widen a declared pin.
    states_in = state.get("states") or []
    declared = _single_state_structure(states_in)
    if declared:
        layers = declared.get("layers", layers)
        substrate = declared.get("substrate", substrate)
        what = " and ".join(
            label
            for key, label in (("layers", "layer stack"), ("substrate", "substrate"))
            if key in declared
        )
        logger.info(
            "[MODELING] State %r declares its own %s; using it as the model",
            states_in[0].get("name"),
            what,
        )
        updates["messages"].append(
            Message(
                role="system",
                content=(
                    f"State {states_in[0].get('name')!r} declares its own {what} "
                    "in the setup; the model is built from that declaration, "
                    "not from the sample description."
                ),
                timestamp=None,
            )
        )

    # ========== Build ModelDefinition ==========
    back_reflection = parsed.get("back_reflection", False)

    intensity_settings = parsed.get("intensity", {})
    intensity = {
        "value": intensity_settings.get("value", 1.0),
        "min": intensity_settings.get("min", 0.7),
        "max": intensity_settings.get("max", 1.1),
        "fixed": intensity_settings.get("fixed", False),
    }

    # Optional flat background — only enabled when the user requested it.
    bg_settings = parsed.get("background", {}) or {}
    background = {
        "enabled": bool(bg_settings.get("enabled", False)),
        "min": bg_settings.get("min", 0.0),
        "max": bg_settings.get("max", 1e-5),
    }
    if "init" in bg_settings or "value" in bg_settings:
        background["init"] = bg_settings.get("init", bg_settings.get("value"))

    try:
        import os

        model_def = {
            "substrate": substrate,
            "layers": layers,
            "ambient": ambient,
            "constraints": parsed.get("constraints", []),
            "back_reflection": back_reflection,
            "data_file": os.path.abspath(state["data_file"]),
            "intensity": intensity,
            "dq_is_fwhm": state.get("dq_is_fwhm", True),
            "sample_broadening": {
                "enabled": False,
                "min": 0.0,
                "max": 0.5,
            },
            "theta_offset": {
                "enabled": False,
                "min": -0.02,
                "max": 0.02,
            },
            "background": background,
        }
        updates["current_model"] = model_def
        updates["model_history"] = [
            {
                "iteration": state.get("iteration", 0),
                "n_layers": len(layers),
                "description": f"{len(layers)}-layer model",
                "definition": model_def,
            }
        ]

        # Multi-state co-refinement: attach states + tie spec (config wins).
        # Read what the user declared before the per-state extraction below
        # writes `layers` onto the states.
        declared_structure = any(st.get("layers") for st in states_in)
        try:
            # When the user described per-state (unshared) structural parameters
            # in natural language but supplied no structured tie config, derive
            # them from the description so the default "tie everything across
            # states" set does not wrongly tie a parameter the user said varies
            # per state (e.g. a surface oxide in-air vs in-electrolyte).
            if len(states_in) >= 2:
                # Sample ≠ structure: derive any per-state structural differences
                # ("state 2 has no oxide") from the description, setting that
                # state's own `layers`. Runs before tie extraction so the tie set
                # reflects the final per-state stacks.
                if not any(st.get("layers") for st in states_in):
                    _extract_per_state_structure(
                        state.get("sample_description", ""), model_def, states_in
                    )

                uc = dict(state.get("user_config") or {})
                if not uc.get("shared_parameters") and not uc.get(
                    "unshared_parameters"
                ):
                    unshared = _extract_cross_state_unshared(
                        state.get("sample_description", ""), model_def
                    )
                    if unshared:
                        uc["unshared_parameters"] = unshared
                        # Persist so it survives refinement and is visible in state;
                        # _attach_state_metadata (config wins) applies it below.
                        state["user_config"] = uc
                        updates["user_config"] = uc
            _attach_state_metadata(model_def, state)

        except ValueError as exc:
            updates["error"] = f"Multi-state model setup failed: {exc}"
            hint = _ties_without_declared_structure(
                states_in,
                state.get("user_config") or {},
                model_def,
                declared=declared_structure,
            )
            if hint:
                updates["error"] += f" — {hint}"
            return updates

        tie_warning = _ties_without_declared_structure(
            states_in,
            state.get("user_config") or {},
            model_def,
            declared=declared_structure,
        )
        if tie_warning:
            logger.warning("[MODELING] %s", tie_warning)
            updates["messages"].append(
                Message(role="system", content=tie_warning, timestamp=None)
            )

        # Snapshot the clean intake model as the rewind point. When a later
        # refinement realizes a *reinterpretation* hypothesis (e.g. "the
        # solvent is actually deuterated") that is mutually exclusive with a
        # speculative layer added by an earlier hypothesis, the refiner starts
        # from this baseline instead of stacking both explanations. The bulky
        # per-state Q/R/dR arrays are stripped — the baseline is only ever used
        # as a structural reference, and keeping them would bloat every
        # checkpoint.
        updates["baseline_model"] = _strip_dataset_arrays(model_def)

        # Generate explanation
        explanation = _explain_model(layers, substrate, ambient, features)
        updates["messages"].append(
            Message(role="assistant", content=explanation, timestamp=None)
        )

    except Exception as e:
        updates["error"] = f"Model building failed: {str(e)}"
        updates["messages"] = [
            Message(
                role="system", content=f"Error building model: {str(e)}", timestamp=None
            )
        ]

    return updates


def _get_substrate(parsed: dict, features: dict) -> dict:
    """Determine substrate from description or features."""
    if parsed.get("substrate"):
        return parsed["substrate"]

    # Default to silicon if not specified
    return {
        "name": "silicon",
        "sld": _SILICON_SLD,
        "roughness": 3.0,
        "roughness_max": 15.0,
    }


def _get_ambient(parsed: dict) -> dict:
    """Determine ambient medium."""
    if parsed.get("ambient"):
        return parsed["ambient"]

    # Default to air
    return {
        "name": "air",
        "sld": 0.0,
    }


def _build_layers(parsed: dict, features: dict) -> List[dict]:
    """Build layer list from description and features."""
    layers = []

    # Use described layers as starting point
    if parsed.get("layers"):
        for i, layer in enumerate(parsed["layers"]):
            # Handle None values from LLM parsing with sensible defaults
            sld_known = layer.get("sld") is not None
            sld = layer["sld"] if sld_known else _UNKNOWN_SLD_SEED

            # SLD range: use provided values or calculate defaults
            # Ensure a minimum spread of ±1.5 around the expected value
            provided_sld_min = layer.get("sld_min")
            provided_sld_max = layer.get("sld_max")

            if provided_sld_min is not None and provided_sld_max is not None:
                if provided_sld_min == provided_sld_max:
                    # A window of one point is a pin ("the copper is 6.48, fix
                    # it"), not a narrow range. Widening it is how a stated
                    # constant used to reach the fit as 6.48 ± 2.5.
                    sld_min = sld_max = provided_sld_min
                elif (provided_sld_max - provided_sld_min) < 2.0:
                    # Expand to ensure reasonable fitting flexibility
                    sld_min = max(sld - 2.5, -6.0)
                    sld_max = min(sld + 2.5, 10.0)
                else:
                    sld_min = provided_sld_min
                    sld_max = provided_sld_max
            elif sld_known:
                # Default: ±2.5 around expected value, bounded by physical limits
                sld_min = max(sld - 2.5, -6.0)
                sld_max = min(sld + 2.5, 10.0)
            else:
                # Nothing was parsed, so we do not know which side of the H/D
                # split this layer sits on — and ±2.5 around the seed would
                # decide for it. See _UNKNOWN_SLD_RANGE.
                sld_min, sld_max = _UNKNOWN_SLD_RANGE

            thickness = (
                layer.get("thickness") if layer.get("thickness") is not None else 100.0
            )
            thickness_min = (
                layer.get("thickness_min")
                if layer.get("thickness_min") is not None
                else thickness * 0.5
            )
            thickness_max = (
                layer.get("thickness_max")
                if layer.get("thickness_max") is not None
                else thickness * 2.0
            )
            roughness = (
                layer.get("roughness") if layer.get("roughness") is not None else 5.0
            )
            roughness_max = (
                layer.get("roughness_max")
                if layer.get("roughness_max") is not None
                else 30.0
            )

            layers.append(
                {
                    "name": layer.get("name", f"layer{i + 1}"),
                    "sld": sld,
                    "sld_min": sld_min,
                    "sld_max": sld_max,
                    "thickness": thickness,
                    "thickness_min": thickness_min,
                    "thickness_max": thickness_max,
                    "roughness": roughness,
                    "roughness_max": roughness_max,
                }
            )
            if layer.get("roughness_min") is not None:
                layers[-1]["roughness_min"] = layer["roughness_min"]
            # Carry what the description said to hold constant.
            for _lo, _hi, flag in PINNABLE.values():
                if layer.get(flag):
                    layers[-1][flag] = True

    # If no layers described, use feature estimates
    elif features.get("estimated_n_layers", 0) > 0:
        n_layers = features["estimated_n_layers"]
        total_thickness = features.get("estimated_total_thickness", 100.0)
        avg_thickness = total_thickness / n_layers if n_layers > 0 else 100.0

        for i in range(n_layers):
            layers.append(
                {
                    "name": f"layer{i + 1}",
                    # Nothing was described; the fringes say how many layers
                    # there are and how thick, not what they are made of.
                    "sld": _UNKNOWN_SLD_SEED,
                    "sld_min": _UNKNOWN_SLD_RANGE[0],
                    "sld_max": _UNKNOWN_SLD_RANGE[1],
                    "thickness": avg_thickness,
                    "thickness_min": avg_thickness * 0.5,
                    "thickness_max": avg_thickness * 2.0,
                    "roughness": features.get("estimated_roughness", 5.0),
                    "roughness_max": 30.0,
                }
            )

    # Apply feature-based refinements
    if layers and features:
        # Use estimated roughness — never on a roughness that is held.
        if features.get("estimated_roughness"):
            for layer in layers:
                if is_pinned(layer, "roughness"):
                    continue
                layer["roughness"] = min(
                    layer["roughness"], features["estimated_roughness"]
                )

        # Widen thickness range to include feature-based estimate — unless the
        # thickness is held, in which case the fringes do not get a say.
        est_thick = features.get("estimated_total_thickness")
        if est_thick and len(layers) == 1 and not is_pinned(layers[0], "thickness"):
            user_thick = layers[0]["thickness"]
            # Keep user-described value as starting point; widen range
            # to include both the user value and the feature estimate.
            layers[0]["thickness_min"] = min(
                layers[0]["thickness_min"],
                user_thick * 0.5,
                est_thick * 0.5,
            )
            layers[0]["thickness_max"] = max(
                layers[0]["thickness_max"],
                user_thick * 2.0,
                est_thick * 2.0,
            )

    return layers


def build_refl1d_script(
    layers: List[dict],
    substrate: dict,
    ambient: dict,
    data_file: str,
    back_reflection: bool = False,
    intensity: dict = None,
    dq_is_fwhm: bool = True,
) -> str:
    """
    Generate refl1d Python script for the model.

    Args:
        layers: List of layer dictionaries
        substrate: Substrate info
        ambient: Ambient info
        data_file: Path to data file
        back_reflection: If True, neutrons come from substrate side
        intensity: Dict with value, min, max, fixed for probe intensity
        dq_is_fwhm: Whether the dQ column in the data file is FWHM (True)
            or 1-sigma (False). Passed through to load4(FWHM=...).

    Returns:
        Python script string
    """
    # Default intensity settings
    if intensity is None:
        intensity = {"value": 1.0, "min": 0.9, "max": 1.1, "fixed": False}
    import os

    # Use absolute path so the model can be run from any directory
    abs_data_file = os.path.abspath(data_file)

    lines = [
        '"""',
        "Auto-generated refl1d model.",
        '"""',
        "",
        "import warnings",
        "from refl1d.names import *",
        "",
        "# Suppress refl1d deprecation warnings",
        'warnings.filterwarnings("ignore", category=UserWarning, module="refl1d")',
        "",
        "# ========== Load Data ==========",
        f'probe = load4("{abs_data_file}", FWHM={dq_is_fwhm})',
    ]

    lines.extend(
        [
            "",
            "# ========== Materials ==========",
            f'substrate = SLD(name="{substrate["name"]}", rho={substrate["sld"]:.4f})',
            f'ambient = SLD(name="{ambient["name"]}", rho={ambient["sld"]:.4f})',
        ]
    )

    # Define layer materials
    for i, layer in enumerate(layers):
        lines.append(
            f'material{i + 1} = SLD(name="{layer["name"]}", rho={layer["sld"]:.4f})'
        )

    lines.extend(
        [
            "",
            "# ========== Sample Structure ==========",
        ]
    )

    # Build sample stack
    # Stack is always ordered in beam direction (first element is where beam enters)
    if back_reflection:
        # Back reflection: neutrons come from substrate side
        # Beam sees: ambient first, then layers (reversed), then substrate
        # Example: sample = THF(0, roughness) | Cu(...) | Ti(...) | Si
        lines.append("# Neutrons come from substrate side (back reflection)")
        lines.append(
            "# Stack ordered in beam direction: ambient -> layers -> substrate"
        )
        stack_parts = [
            "ambient(0, {:.1f})".format(layers[-1]["roughness"] if layers else 3.0)
        ]
        # Add layers in reverse order (furthest from substrate first, i.e. closest to ambient)
        for i in reversed(range(len(layers))):
            layer = layers[i]
            stack_parts.append(
                f"material{i + 1}({layer['thickness']:.1f}, {layer['roughness']:.1f})"
            )
        stack_parts.append("substrate")
    else:
        # Normal geometry: neutrons come from ambient side
        # Stack: substrate | layer1 | layer2 | ... | ambient
        lines.append("# Built from substrate (bottom) to ambient (top)")
        stack_parts = [f"substrate(0, {substrate.get('roughness', 3.0):.1f})"]
        for i, layer in enumerate(layers):
            stack_parts.append(
                f"material{i + 1}({layer['thickness']:.1f}, {layer['roughness']:.1f})"
            )
        stack_parts.append("ambient")

    lines.append(f"sample = {' | '.join(stack_parts)}")

    lines.extend(
        [
            "",
            "# ========== Fit Parameters ==========",
        ]
    )

    # Ambient SLD - allow to vary if not air
    if ambient.get("name", "").lower() != "air" and ambient.get("sld", 0) != 0:
        ambient_sld = ambient["sld"]
        # Use explicit bounds if provided, otherwise ±20% variation
        ambient_min = ambient.get("sld_min", max(ambient_sld * 0.8, -1.0))
        ambient_max = ambient.get("sld_max", ambient_sld * 1.2)
        # Back reflection: ambient is first (index 0)
        # Normal geometry: ambient is last (index len(layers) + 1)
        ambient_idx = 0 if back_reflection else len(layers) + 1
        lines.append(
            f"sample[{ambient_idx}].material.rho.range({ambient_min:.2f}, {ambient_max:.2f})"
        )

    # Add parameter ranges for layers
    for i, layer in enumerate(layers):
        if back_reflection:
            # In back reflection: ambient is index 0, layers are reversed
            # layers[i] corresponds to material{i+1}, which is at index (n - i)
            # e.g., for 2 layers: layers[0]=material1 at idx 2, layers[1]=material2 at idx 1
            idx = len(layers) - i
        else:
            # In normal geometry: substrate is index 0, layers start at index 1
            idx = i + 1

        # Thickness
        t_min = layer.get("thickness_min", layer["thickness"] * 0.5)
        t_max = layer.get("thickness_max", layer["thickness"] * 2.0)
        lines.append(f"sample[{idx}].thickness.range({t_min:.1f}, {t_max:.1f})")

        # SLD
        lines.append(
            f"sample[{idx}].material.rho.range({layer['sld_min']:.2f}, {layer['sld_max']:.2f})"
        )

        # Roughness
        r_max = layer.get("roughness_max", 30.0)
        lines.append(f"sample[{idx}].interface.range(0, {r_max:.1f})")

    # First-element interface roughness (leftmost medium in the stack)
    if back_reflection:
        # Ambient is first: vary ambient/layer interface roughness
        lines.append("sample[0].interface.range(0, 30.0)")
    else:
        # Substrate is first: vary substrate/layer interface roughness
        sub_rough_max = substrate.get("roughness_max", 15.0)
        lines.append(f"sample[0].interface.range(0, {sub_rough_max:.1f})")
    # Probe intensity normalization
    if not intensity.get("fixed", False):
        lines.extend(
            [
                "",
                "# ========== Probe Intensity ===========",
                "# Allow intensity to vary to account for normalization uncertainty",
                f"probe.intensity.range({intensity['min']:.2f}, {intensity['max']:.2f})",
            ]
        )
    lines.extend(
        [
            "",
            "# ========== Experiment ==========",
            "experiment = Experiment(probe=probe, sample=sample)",
            "problem = FitProblem(experiment)",
        ]
    )

    return "\n".join(lines)


def _explain_model(layers: list, substrate: dict, ambient: dict, features: dict) -> str:
    """Generate human-readable model explanation."""
    lines = ["**Proposed Model:**"]
    lines.append("")
    lines.append(f"- **Ambient:** {ambient['name']} (SLD = {ambient['sld']:.2f})")

    for i, layer in enumerate(layers, 1):
        lines.append(
            f"- **Layer {i}:** {layer['name']} "
            f"(d = {layer['thickness']:.0f} Å, SLD = {layer['sld']:.2f}, "
            f"σ = {layer['roughness']:.1f} Å)"
        )

    lines.append(
        f"- **Substrate:** {substrate['name']} "
        f"(SLD = {substrate['sld']:.2f}, σ = {substrate.get('roughness', 3):.1f} Å)"
    )

    lines.append("")
    lines.append("**Parameter ranges:**")
    for i, layer in enumerate(layers, 1):
        t_min = layer.get("thickness_min", layer["thickness"] * 0.5)
        t_max = layer.get("thickness_max", layer["thickness"] * 2.0)
        # A layer declared in a setup may omit its SLD window; show the one
        # the builder will apply (`_build_sample`).
        s_min = layer.get("sld_min", layer["sld"] - 2.5)
        s_max = layer.get("sld_max", layer["sld"] + 2.5)
        # A held parameter is stated as such: whether a "fix this" took effect
        # must be readable here, not only in the exported problem.
        d_text = (
            f"d fixed at {layer['thickness']:.0f} Å"
            if is_pinned(layer, "thickness")
            else f"d ∈ [{t_min:.0f}, {t_max:.0f}] Å"
        )
        sld_text = (
            f"SLD fixed at {layer['sld']:.2f}"
            if is_pinned(layer, "sld")
            else f"SLD ∈ [{s_min:.1f}, {s_max:.1f}]"
        )
        rough_text = (
            f"σ fixed at {layer['roughness']:.1f} Å"
            if is_pinned(layer, "roughness")
            else f"σ ∈ [0, {layer.get('roughness_max', 30):.0f}] Å"
        )
        lines.append(f"- Layer {i}: {d_text}, {sld_text}, {rough_text}")
    if is_pinned(ambient, "sld"):
        lines.append(f"- Ambient: SLD fixed at {ambient['sld']:.2f}")
    if is_pinned(substrate, "roughness"):
        lines.append(f"- Substrate: σ fixed at {substrate.get('roughness', 3):.1f} Å")

    return "\n".join(lines)


# ============================================================================
# Refinement helpers
# ============================================================================


def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences from LLM output."""
    # Remove ```python ... ``` wrapping
    text = re.sub(r"^```python\s*\n", "", text)
    text = re.sub(r"^```\s*\n", "", text)
    text = re.sub(r"\n```\s*$", "", text)
    return text.strip()


def _validate_model_script(script: str) -> bool:
    """Check that a model script has the minimum required components."""
    required = [
        "load4(",  # Data loading
        "SLD(",  # Material definition
        "sample =",  # Sample stack
        "Experiment(",  # Experiment setup
        "FitProblem(",  # Problem definition
    ]
    # At least 4 out of 5 required (allow minor variations)
    matches = sum(1 for r in required if r in script)
    return matches >= 4


def _widen_all_bounds(model: str) -> str:
    """Fallback: widen all parameter bounds by 50% in the existing model."""
    range_pattern = r"\.range\((-?\d+\.?\d*),\s*(-?\d+\.?\d*)\)"

    def widen(match):
        low, high = float(match.group(1)), float(match.group(2))
        spread = high - low
        new_low = low - spread * 0.25
        new_high = high + spread * 0.25
        return f".range({new_low:.2f}, {new_high:.2f})"

    return re.sub(range_pattern, widen, model)


def _fix_sld_attr_access(script: str) -> str:
    """Fix LLM-generated scripts that use ``var.material.rho`` or
    ``var.thickness`` instead of ``sample[i].material.rho`` etc.

    ``SLD(...)`` objects do not have ``.material``, ``.thickness``, or
    ``.interface`` — those attributes only exist on ``Slab`` objects inside
    the sample stack.  This function rewrites offending lines to use
    ``sample[i]`` indexing by matching variable names to sample stack order.
    """
    # 1. Build var_name → sample index mapping from the sample stack.
    #    Pattern: lines like ``  var(thickness, roughness)`` or ``| var(...)``
    stack_pat = re.compile(r"^\s*\|?\s*(\w+)\s*\(", re.MULTILINE)
    # Find the sample block by matching balanced parens (non-greedy `?`
    # would stop at the first `)` inside the nested calls).
    header = re.search(r"sample\s*=\s*\(", script)
    if not header:
        return script
    depth, start = 1, header.end()
    for pos in range(start, len(script)):
        if script[pos] == "(":
            depth += 1
        elif script[pos] == ")":
            depth -= 1
            if depth == 0:
                break
    sample_body = script[start:pos]

    var_to_idx: dict[str, int] = {}
    for idx, m in enumerate(stack_pat.finditer(sample_body)):
        var_to_idx[m.group(1)] = idx

    if not var_to_idx:
        return script

    # 2. Rewrite offending lines.
    #    Match:  <var>.<attr>.range(...)  or  <var>.material.<attr>.range(...)
    #    where <var> is one of the sample-stack variable names.
    #    Sort longest-first so "copper_oxide" matches before "copper".
    var_names = "|".join(
        re.escape(v) for v in sorted(var_to_idx, key=len, reverse=True)
    )
    bad_pat = re.compile(
        rf"^(\s*)({var_names})\.(material\.|)(thickness|interface|rho)"
        rf"(\.range\([^)]*\).*)",
        re.MULTILINE,
    )

    def _rewrite(m: re.Match) -> str:
        indent = m.group(1)
        var = m.group(2)
        # mat_prefix = m.group(3)  # 'material.' or ''
        attr = m.group(4)
        rest = m.group(5)
        idx = var_to_idx[var]

        if attr == "rho":
            return f"{indent}sample[{idx}].material.rho{rest}"
        else:
            return f"{indent}sample[{idx}].{attr}{rest}"

    fixed = bad_pat.sub(_rewrite, script)
    if fixed != script:
        n = len(bad_pat.findall(script))
        logger.info(
            "[MODELING] Fixed %d SLD-attribute lines (var.attr → sample[i].attr)",
            n,
        )
    return fixed


def _summarize_model_changes(old_model: str, new_model: str) -> list[str]:
    """Summarize differences between old and new model scripts."""
    changes = []

    # Count layers
    old_layers = len(re.findall(r"material\d+\s*=\s*SLD\(", old_model))
    new_layers = len(re.findall(r"material\d+\s*=\s*SLD\(", new_model))
    if new_layers != old_layers:
        changes.append(f"Layer count changed: {old_layers} → {new_layers}")

    # Check for new materials
    old_materials = set(re.findall(r'name="([^"]+)"', old_model))
    new_materials = set(re.findall(r'name="([^"]+)"', new_model))
    added = new_materials - old_materials
    removed = old_materials - new_materials
    if added:
        changes.append(f"Added materials: {', '.join(added)}")
    if removed:
        changes.append(f"Removed materials: {', '.join(removed)}")

    # Check for bound changes
    old_ranges = re.findall(r"\.range\((-?\d+\.?\d*),\s*(-?\d+\.?\d*)\)", old_model)
    new_ranges = re.findall(r"\.range\((-?\d+\.?\d*),\s*(-?\d+\.?\d*)\)", new_model)
    if len(new_ranges) != len(old_ranges):
        changes.append(
            f"Number of fit parameters changed: {len(old_ranges)} → {len(new_ranges)}"
        )

    if not changes:
        changes.append("Parameter values and bounds adjusted")

    return changes


def _format_refinement_explanation(
    changes: list[str],
    issues: list[str],
    suggestions: list[str],
    *,
    iteration: int = 0,
) -> str:
    """Format a human-readable explanation of the model refinement."""
    header = (
        f"**Model Refinement (iteration {iteration}):**"
        if iteration
        else "**Model Refinement:**"
    )
    lines = [header]
    lines.append("")

    if issues:
        lines.append(f"Addressing {len(issues)} issue(s) from evaluation above.")
        lines.append("")

    lines.append("**Changes made:**")
    for change in changes:
        lines.append(f"- {change}")
    lines.append("")
    lines.append("*Re-running fit with refined model...*")

    return "\n".join(lines)


# ============================================================================
# JSON model refinement helpers
# ============================================================================


def _parse_model_json(raw: str) -> dict | None:
    """Parse LLM output as a ModelDefinition JSON.

    Returns the parsed dict or *None* if parsing / validation fails.
    """
    import json as _json
    import regex

    def _fix_json(t: str) -> str:
        """Remove trailing commas and single-line comments."""
        import re as _re

        t = _re.sub(r"//[^\n]*", "", t)
        t = _re.sub(r",\s*([}\]])", r"\1", t)
        return t

    # Try direct parse first
    try:
        obj = _json.loads(_fix_json(raw))
        if _validate_model_json(obj):
            return obj
    except _json.JSONDecodeError:
        pass

    # Try extracting JSON from surrounding text
    m = regex.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            obj = _json.loads(_fix_json(m.group(0)))
            if _validate_model_json(obj):
                return obj
        except _json.JSONDecodeError:
            pass

    return None


def _validate_model_json(obj: dict) -> bool:
    """Check that a parsed dict has minimum required ModelDefinition fields."""
    if not isinstance(obj, dict):
        return False
    required = {"substrate", "layers", "ambient"}
    if not required.issubset(obj.keys()):
        return False
    if not isinstance(obj["layers"], list):
        return False
    if not isinstance(obj["substrate"], dict) or "sld" not in obj["substrate"]:
        return False
    if not isinstance(obj["ambient"], dict) or "sld" not in obj["ambient"]:
        return False
    # Per-state structure (sample != structure): a state may carry its own
    # complete `layers` / `substrate`. When present they must be well-formed,
    # otherwise reject the parse so the deterministic fallback takes over.
    for st in obj.get("states") or []:
        if not isinstance(st, dict):
            return False
        if "layers" in st and not isinstance(st["layers"], list):
            return False
        if "substrate" in st and (
            not isinstance(st["substrate"], dict) or "sld" not in st["substrate"]
        ):
            return False
    # Two layers of one stack under one name give two parameters one name, and
    # the builder refuses that. Reject it here, where the refinement can fall
    # back to the previous model, rather than there, where the fit fails.
    stacks = [obj["layers"]] + [
        st["layers"] for st in obj.get("states") or [] if "layers" in st
    ]
    for stack in stacks:
        names = [layer.get("name") for layer in stack if isinstance(layer, dict)]
        if len(names) != len(set(names)):
            return False
    return True


def _dedupe_layer_names(layers: List[dict]) -> List[str]:
    """Give repeated layer names a numeric suffix, in place.

    A parsed description can legitimately name one material twice — a Ti
    adhesion layer and a Ti cap. Parameters are named after their layer, so
    the builder refuses a stack with a repeated name; the second ``Ti``
    becomes ``Ti (2)``. Returns a description of each rename, for the
    transcript.
    """
    seen: Dict[str, int] = {}
    taken = {layer.get("name") for layer in layers}
    renamed: List[str] = []
    for layer in layers:
        name = layer.get("name")
        seen[name] = seen.get(name, 0) + 1
        if seen[name] == 1:
            continue
        n = seen[name]
        while f"{name} ({n})" in taken:
            n += 1
        layer["name"] = f"{name} ({n})"
        taken.add(layer["name"])
        renamed.append(f"{name} → {layer['name']}")
    return renamed


def _widen_all_bounds_json(model: dict) -> dict:
    """Fallback: widen all layer bounds by 50% in a ModelDefinition.

    A held parameter (:func:`~aure.nodes.model_builder.is_pinned`) is left
    exactly as it is. A zero-width window used to survive here only because
    half of nothing is nothing; that is now a stated exemption, and it covers
    the ``<key>_fixed`` flag, whose window is not zero-width.
    """

    widened = copy.deepcopy(model)
    for layer in widened.get("layers", []):
        for key_pair in [
            ("sld_min", "sld_max", "sld"),
            ("thickness_min", "thickness_max", "thickness"),
        ]:
            lo_key, hi_key, val_key = key_pair
            if is_pinned(layer, val_key):
                continue
            lo = layer.get(lo_key)
            hi = layer.get(hi_key)
            if lo is not None and hi is not None:
                spread = hi - lo
                layer[lo_key] = lo - spread * 0.25
                layer[hi_key] = hi + spread * 0.25
        # Widen roughness_max
        r_max = layer.get("roughness_max")
        if r_max is not None and not is_pinned(layer, "roughness"):
            layer["roughness_max"] = r_max * 1.5
    return widened


def _apply_fitted_values_to_definition(model: dict, fitted: dict) -> None:
    """Update a ModelDefinition in-place with fitted parameter values."""
    for layer in model.get("layers", []):
        name = layer["name"]
        if f"{name} thickness" in fitted:
            layer["thickness"] = fitted[f"{name} thickness"]
        if f"{name} rho" in fitted:
            layer["sld"] = fitted[f"{name} rho"]
        if f"{name} interface" in fitted:
            layer["roughness"] = fitted[f"{name} interface"]


def _summarize_definition_changes(old_model: dict, new_model: dict) -> list[str]:
    """Summarize differences between two ModelDefinition dicts."""
    changes = []

    old_layers = old_model.get("layers", [])
    new_layers = new_model.get("layers", [])

    if len(new_layers) != len(old_layers):
        changes.append(f"Layer count changed: {len(old_layers)} → {len(new_layers)}")

    old_names = {l["name"] for l in old_layers}
    new_names = {l["name"] for l in new_layers}
    added = new_names - old_names
    removed = old_names - new_names
    if added:
        changes.append(f"Added materials: {', '.join(sorted(added))}")
    if removed:
        changes.append(f"Removed materials: {', '.join(sorted(removed))}")

    # All numeric attributes that can change on a layer
    _LAYER_ATTRS = (
        "sld",
        "sld_min",
        "sld_max",
        "thickness",
        "thickness_min",
        "thickness_max",
        "roughness",
        "roughness_min",
        "roughness_max",
    )

    # Check for changes in matched layers
    for nl in new_layers:
        for ol in old_layers:
            if nl["name"] == ol["name"]:
                for attr in _LAYER_ATTRS:
                    ov = ol.get(attr)
                    nv = nl.get(attr)
                    if ov is not None and nv is not None and abs(nv - ov) > 0.01:
                        changes.append(f"{nl['name']} {attr}: {ov} → {nv}")
                    elif ov is None and nv is not None:
                        changes.append(f"{nl['name']} {attr}: (unset) → {nv}")
                    elif ov is not None and nv is None:
                        changes.append(f"{nl['name']} {attr}: {ov} → (removed)")
                break

    # Check ambient changes
    _AMB_ATTRS = ("sld", "sld_min", "sld_max", "roughness", "roughness_max")
    old_amb = old_model.get("ambient", {})
    new_amb = new_model.get("ambient", {})
    if old_amb.get("name") != new_amb.get("name"):
        changes.append(
            f"Ambient changed: {old_amb.get('name', '?')} → {new_amb.get('name', '?')}"
        )
    for attr in _AMB_ATTRS:
        ov = old_amb.get(attr)
        nv = new_amb.get(attr)
        if ov is not None and nv is not None and abs(nv - ov) > 0.01:
            changes.append(f"Ambient {attr}: {ov} → {nv}")
        elif ov is None and nv is not None:
            changes.append(f"Ambient {attr}: (unset) → {nv}")

    # Check substrate changes
    old_sub = old_model.get("substrate", {})
    new_sub = new_model.get("substrate", {})
    for attr in ("sld", "roughness", "roughness_max"):
        ov = old_sub.get(attr)
        nv = new_sub.get(attr)
        if ov is not None and nv is not None and abs(nv - ov) > 0.01:
            changes.append(f"Substrate {attr}: {ov} → {nv}")

    # Check intensity changes
    old_int = old_model.get("intensity", {})
    new_int = new_model.get("intensity", {})
    for attr in ("value", "min", "max"):
        ov = old_int.get(attr)
        nv = new_int.get(attr)
        if ov is not None and nv is not None and abs(nv - ov) > 0.01:
            changes.append(f"Intensity {attr}: {ov} → {nv}")

    changes.extend(_summarize_state_structure_changes(old_model, new_model))
    changes.extend(_summarize_tie_changes(old_model, new_model))

    if not changes:
        changes.append("Parameter values and bounds adjusted")

    return changes


def _effective_state_layers(model: dict) -> dict:
    """Map state name → the layer names that state actually fits.

    A state without its own ``layers`` inherits the model-level template, which
    is what :func:`~aure.nodes.model_builder._state_overrides` does at build
    time; mirroring it here means the diff reports what the FIT will see rather
    than what the JSON happens to spell out.
    """
    template = [
        layer.get("name")
        for layer in (model.get("layers") or [])
        if isinstance(layer, dict)
    ]
    out: dict[str, list] = {}
    for st in model.get("states") or []:
        name = st.get("name")
        if not name:
            continue
        own = st.get("layers")
        out[name] = (
            [layer.get("name") for layer in own if isinstance(layer, dict)]
            if own is not None
            else list(template)
        )
    return out


def _summarize_state_structure_changes(old_model: dict, new_model: dict) -> list[str]:
    """Report per-state stack differences (sample != structure).

    The top-level diff only sees the shared template, so a change made to ONE
    state's own ``layers`` — the whole point of a per-state structure —
    produced an empty "Changes made" list. A structural claim scoped to a
    single state is exactly the kind of decision that has to be in the
    transcript.
    """
    old_by_state = _effective_state_layers(old_model)
    new_by_state = _effective_state_layers(new_model)
    changes: list[str] = []
    for name, new_layers in new_by_state.items():
        old_layers = old_by_state.get(name)
        if old_layers is None or old_layers == new_layers:
            continue
        added = [n for n in new_layers if n not in old_layers]
        removed = [n for n in old_layers if n not in new_layers]
        if added:
            changes.append(f"State '{name}': added layer(s) {', '.join(added)}")
        if removed:
            changes.append(f"State '{name}': removed layer(s) {', '.join(removed)}")
        if not added and not removed:
            changes.append(
                f"State '{name}': layer order changed to {' / '.join(new_layers)}"
            )
    return changes


def _summarize_tie_changes(old_model: dict, new_model: dict) -> list[str]:
    """Report changes to the cross-state tie spec.

    Which parameters are tied across states is a physics decision — a tie
    forces one number onto two quantities that a structural change may have
    just made non-equivalent — so a change to it belongs next to the structural
    change that motivated it, not only in the logs. The model's stated reason
    (``tie_rationale``) is surfaced separately by the caller; this half is
    deterministic and does not depend on the LLM having explained itself.
    """
    changes: list[str] = []
    for key, verb in (
        ("shared_parameters", "tied across states"),
        ("unshared_parameters", "untied (per-state)"),
    ):
        old_spec = set(old_model.get(key) or [])
        new_spec = set(new_model.get(key) or [])
        added = sorted(new_spec - old_spec)
        removed = sorted(old_spec - new_spec)
        if added:
            changes.append(f"Now {verb}: {', '.join(added)}")
        if removed:
            changes.append(f"No longer {verb}: {', '.join(removed)}")
    return changes
