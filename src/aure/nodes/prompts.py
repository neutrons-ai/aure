"""
LLM prompts for the reflectivity analysis workflow.

This module contains prompt templates for:
- Parsing sample descriptions into structured data
- Generating model reasoning
- Interpreting fit results
- Suggesting refinements

Note: LLM invocation is handled separately in the workflow nodes using
the llm module. This file only contains prompt templates and formatting helpers.
"""

from typing import Dict, Any

from ..tools.feature_tools import format_critical_edge_line

#: What a prompt says under its Domain Knowledge heading when skills are
#: active. The skill text itself is the system message
#: (:func:`aure.llm.prompt_messages`): kept out of the prompt, it renders the
#: same bytes for every call with the same skills, which is what lets the
#: provider serve it from its prompt cache.
DOMAIN_KNOWLEDGE_IN_SYSTEM = "(given in the system message)"

#: What a prompt says under that heading when no skill is active.
NO_DOMAIN_KNOWLEDGE = "(no additional domain knowledge)"


def domain_knowledge(skill_context: str) -> str:
    """The line a prompt carries under its Domain Knowledge heading."""
    return DOMAIN_KNOWLEDGE_IN_SYSTEM if skill_context else NO_DOMAIN_KNOWLEDGE


# ============================================================================
# SAMPLE DESCRIPTION PARSING
# ============================================================================

SAMPLE_PARSE_PROMPT = """You are analyzing a neutron reflectivity experiment.
The user describes their sample as:

"{description}"

{hypothesis_section}

## Domain Knowledge
{domain_knowledge}

Extract the following information in JSON format:
{{
    "substrate": {{
        "name": "material name",
        "sld": <SLD value in 10^-6 Å^-2>,
        "roughness": <estimated roughness in Å, default 3>
    }},
    "layers": [
        {{
            "name": "material name",
            "sld": <SLD value>,
            "sld_min": <minimum possible SLD>,
            "sld_max": <maximum possible SLD>,
            "sld_fixed": <true ONLY if the user says this SLD is known and must not be fitted, otherwise omit>,
            "thickness": <thickness in Å>,
            "thickness_fixed": <true ONLY if the user says this thickness is known and must not be fitted, otherwise omit>,
            "roughness": <roughness in Å, default 5>,
            "roughness_fixed": <true ONLY if the user says this roughness is known and must not be fitted, otherwise omit>
        }}
    ],
    "ambient": {{
        "name": "material name (air, D2O, H2O, THF, dTHF, etc.)",
        "sld": <SLD value>,
        "sld_min": <minimum SLD if user specifies a range, otherwise omit>,
        "sld_max": <maximum SLD if user specifies a range, otherwise omit>,
        "sld_fixed": <true ONLY if the user says the ambient SLD is known and must not be fitted, otherwise omit>
    }},
    "constraints": ["list of any constraints mentioned"],
    "hypothesis": "the hypothesis to test, if any",
    "back_reflection": <true if neutrons come from substrate side, false otherwise>,
    "intensity": {{
        "value": <starting intensity normalization, default 1.0>,
        "min": <minimum intensity, default 0.7>,
        "max": <maximum intensity, default 1.1>,
        "fixed": <true if data is perfectly normalized and intensity should not vary>
    }},
    "background": {{
        "enabled": <true ONLY if the user asks to fit/add a flat background, else false>,
        "min": <minimum background, default 0.0>,
        "max": <maximum background, default 1e-5>
    }}
}}

Intensity normalization:
- By default, allow intensity to vary between 0.7 and 1.1 to account for normalization uncertainty
- If user says "data is perfectly normalized" or similar, set fixed=true
- If user says "data needs large normalization correction" or similar, expand the range (e.g., 0.5 to 1.3)

Known constants ("fix this"):
- When the user states that a value is KNOWN and must be held — "the copper is bulk copper,
  6.48, fix it", "hold the solvent SLD at 6.2", "do not fit the oxide thickness" — set the
  value AND its flag: "sld_fixed": true on that layer (or on the ambient), "thickness_fixed"
  or "roughness_fixed": true on that layer ("roughness_fixed" on the substrate for its own
  roughness). Every parameter is fixed the same way: its value, plus "<name>_fixed": true.
  A fixed parameter is held at its value and is not fitted at all.
- Set a flag ONLY for a value the user asks to fix or says is known exactly. A value that is
  merely given ("copper, SLD about 6.5", "roughly 50 nm thick") is a starting point: leave
  the flag out so it is fitted. Never fix a value to make the fit easier.
- "Fix both" after naming two values fixes both of them.

Flat background:
- A constant incoherent background added to the reflectivity (R_total = intensity*R + background).
- Set background.enabled=true ONLY when the user explicitly asks to fit or add a background
  (e.g. "fit a flat background", "account for the background", "the data isn't background-subtracted").
  Otherwise leave it disabled. When enabled, a single background is fit and tied across all
  data files of each measurement state.

EXPECTED / TENTATIVE LAYERS (keep these OUT of the baseline):
- The "layers" list is the BASELINE structure — include ONLY layers the user
  states are actually present.
- If the description or hypothesis merely suggests a layer MIGHT be present
  (e.g., "we expect lithium plating", "there may be a native oxide", "likely
  to form an SEI layer", "oxide should reduce away"), do NOT add it to
  "layers". Tentative layers are handled separately as ranked structural
  hypotheses and are tested only if the baseline fit needs them.
- When unsure whether a layer is confirmed-present or merely expected, leave
  it OUT of the baseline.

IMPORTANT:
- If thickness is given in nm, convert to Å (1 nm = 10 Å).
- If the user mentions neutrons coming from the substrate side, or back reflection,
  or measuring through the substrate, set back_reflection to true.
- Pay attention to what the ambient medium is - it may be a solvent like THF, not air.
- If a value is not specified, use reasonable defaults based on the material.
"""


def format_sample_parse_prompt(
    description: str,
    hypothesis: str | None = None,
    skill_context: str = "",
) -> str:
    """
    Format the sample parsing prompt with the given description.

    Args:
        description: Free-form sample description from the user
        hypothesis: Optional hypothesis to test
        skill_context: Concatenated skill bodies. Not rendered here: the
            call site sends them as the system message
            (:func:`aure.llm.prompt_messages`), and the prompt says so.

    Returns:
        Formatted prompt string ready for LLM invocation
    """
    hypothesis_section = ""
    if hypothesis:
        hypothesis_section = f"The hypothesis to test is: {hypothesis}"

    return SAMPLE_PARSE_PROMPT.format(
        description=description,
        hypothesis_section=hypothesis_section,
        domain_knowledge=domain_knowledge(skill_context),
    )


# ============================================================================
# STRUCTURAL HYPOTHESIS RANKING
# ============================================================================

STRUCTURAL_HYPOTHESIS_PROMPT = """You are producing a ranked list of candidate
structural changes for a neutron reflectivity analysis. The analysis will
start by fitting the baseline model below; this list is consulted only when
parameter-only refinement fails to reach the χ² acceptance threshold.

## Domain Knowledge (active skills)
{domain_knowledge}

## Sample Description
{sample_description}

## Baseline Parsed Model
- Substrate: {substrate}
- Layers (substrate → ambient): {layers}
- Ambient: {ambient}
- Back-reflection geometry: {back_reflection}

## Measurement States (co-refinement)
{states_section}

## User's Stated Hypothesis
{user_hypothesis}

## Run Title from the Data File Header (weak evidence)
{run_titles}

## What the Data Show (hints, not measurements)
{data_hints}

## Task

Follow the `structural-hypothesis-ranking` skill. Enumerate plausible
structural changes to this baseline model, ranked by expected value.

If the user stated a hypothesis or a tentative ("may be", "expected",
"likely to form") layer above, you MUST turn it into one (or more)
hypotheses and rank it at the TOP of the list (highest expected value),
reformatted into the standard fields below, with `skill_source` set to
"user". Reword it to align with the workflow but preserve the user's intent.
What the user's hypothesis puts in the first model is the baseline above, not a
change to test later: produce no hypothesis for it. A pending entry for it reads
as a model still to be fitted, and the loop goes back to it.

The run title above, when present, is free-form text typed by the instrument
operator at measurement time. It is WEAK evidence: it may be stale,
abbreviated, copied from a previous run, or simply wrong. Treat it only as a
source of candidate hypotheses — never as a correction to the Sample
Description or the Baseline Parsed Model above, and never as grounds for a
change the data could not distinguish. If it merely restates what the
description already says, produce no hypothesis from it.

When the title does point at something the description omits — an isotope
("d8", "d-THF", "D2O"), a material, or a layer — emit that as a hypothesis
with `skill_source` set to "header", and quote the exact substring you relied
on in the `rationale` (e.g. `header: "d8-THF" implies a deuterated solvent`)
so a reader can check the inference against the file. Rank header-derived
hypotheses below any user hypothesis but above the skill-derived ones.

Hypotheses may also be *reinterpretations* — not every hypothesis adds or
removes a layer. A reinterpretation re-labels an EXISTING material's SLD/isotope
rather than changing the layer stack. The most important one: when the ambient
is a liquid whose isotope was not specified, propose reinterpreting it as a
**deuterated solvent** (ambient SLD ≈ 0 → the D-form value, over a wide range
spanning both). List this even when the layer stack already looks complete — the
missing piece is the ambient's isotope, not a layer.

A hedged statement is not a confirmed one. When the description says what a
material is with a hedge ("likely", "probably", "should be", "we think",
"presumably"), list the alternative as a reinterpretation hypothesis, in either
direction: an ambient described as "likely deuterated" gets a hypothesis that
it is the protonated solvent (its H-form SLD with a narrow range around it),
just as an unstated isotope gets the deuterated one. The baseline keeps what
the description says; the alternative is something to test. Rank it below the
user's own hypotheses.

"What the Data Show" may report a critical edge. It is a hint that some medium
the beam reaches has a higher SLD than the incident medium, by roughly the
contrast given. Ask whether the baseline model above contains such a medium. If
it does, the edge needs no hypothesis. If it does not, propose what could carry
that contrast as hypotheses to test, citing the edge in the `rationale`: a
liquid ambient that is deuterated, or partly so, when its isotope was not
stated; or a thick layer with a high SLD. The edge does not say which, and its
position is approximate, so do not copy its contrast into an SLD value or
range: take values from the materials. Rank what you infer from the data below
the user's own hypotheses.

A hypothesis may also be scoped to a SUBSET OF THE STATES listed above, when
more than one state is present. The states share a layer template, but they are
different physical conditions and their structure may genuinely differ — an
oxide present in air and reduced away under potential, a swollen layer only in
the solvent state, an SEI that forms only after cycling. Use the `states` field
for that:

- `states: []` (or omitted) — the change applies to EVERY state, i.e. to the
  shared template. This is the default and the only option for a single state.
- `states: ["<name>", …]` — the change applies to those states ALONE. Use the
  exact names from the Measurement States section.

Scope a hypothesis narrowly only when the description, the user's hypothesis,
or the domain skills give a REASON the states should differ structurally. A
layer that plainly belongs to the sample itself (a substrate oxide, a deposited
film) is shared: scoping it to one state is a worse, less parsimonious version
of the same hypothesis. When in doubt, leave `states` empty.

For each hypothesis, produce:
- `title`: one short line
- `rationale`: one sentence citing an active skill by name (or the user)
- `change`: the concrete edit in neutral terms — for a layer change: insertion
  point, thickness range Å, SLD range 10⁻⁶ Å⁻², roughness range Å; for a
  reinterpretation: the material and its new SLD value + range (no layer added)
- `skill_source`: name of the skill motivating the hypothesis, or "user"
- `states`: the state names this applies to, or `[]` for all states

Return 2–6 hypotheses in rank order. If no structural change OR reinterpretation
is plausible (e.g. the user has specified a complete model in a non-liquid
ambient and all relevant skills are satisfied), return an empty list.

Apply the ranking criteria and the "avoid unless justified" list from the
`structural-hypothesis-ranking` skill. Do NOT include changes to the
back-reflection geometry, the stacking order, the data file, or fitting
method.

Respond with ONLY a JSON array of objects:

```json
[
  {{
    "title": "Add native cuprous oxide on top of Cu",
    "rationale": "metal-oxide-interfaces: an outermost Cu layer exposed to D2O develops a 10-50 A native oxide unless otherwise stated; the resolvable one is cuprous, since CuO at 6.46 is nearly contrast-matched to Cu at 6.55",
    "change": "insert a CuOx layer of 10-50 A (SLD bounds 4.0-6.5; typically 4.2-5.5, porous to dense Cu2O) between Cu and D2O, roughness 3-15 A",
    "skill_source": "metal-oxide-interfaces",
    "states": []
  }}
]
```

Output ONLY the JSON array, no markdown fences, no other text.
"""


_NO_RUN_TITLES = "(none available — infer nothing from the file name)"


_NO_STATES = (
    "  (single-state analysis — every change applies to the whole model; "
    'leave "states" empty)'
)


def _format_states_section(state_names: list | None) -> str:
    """Render the run's measurement states for the hypothesis prompts.

    Without this the hypothesis prompts see a single flattened stack and have
    no vocabulary for "this layer is in one state only" — the change is not
    merely unranked, it is inexpressible. Rendered even for a single state, so
    the absence of states is stated rather than left to inference.
    """
    names = [str(n) for n in (state_names or []) if str(n).strip()]
    if len(names) < 2:
        return _NO_STATES
    lines = [f"  - `{n}`" for n in names]
    lines.append("")
    lines.append(
        "  These are different physical STATES of ONE analysis (solvent "
        "contrast, anneal step, applied potential, …), co-refined together. "
        "They share a layer TEMPLATE, but a state may carry its own stack: a "
        "layer can be present in some states and absent in others (an oxide in "
        "air that is reduced away under potential; a swollen layer only in "
        "solvent). A hypothesis may therefore be scoped to a subset of states "
        'via its "states" field.'
    )
    return "\n".join(lines)


def _format_data_hints(features: dict | None) -> str:
    """Render what the data show, for the hypothesis prompts.

    Only the critical edge today. A hint about what to test: the wording is
    :func:`format_critical_edge_line`'s, which gives no absolute SLD.
    """
    edges = (features or {}).get("critical_edges") or []
    lines = [f"- Critical edge: {format_critical_edge_line(e)}" for e in edges[:2]]
    return "\n".join(lines) or "  (no critical edge found in the measured Q range)"


def _format_run_titles(run_titles: list | None) -> str:
    """Render per-state run titles for the hypothesis prompt.

    Renders an explicit "none" when the feature is off or no header carried a
    title, so the model is never left guessing whether the section was omitted
    or genuinely absent — and is told not to substitute the file name for it.
    """
    lines = []
    for entry in run_titles or []:
        if not isinstance(entry, dict):
            continue
        state = str(entry.get("state") or "").strip()
        title = str(entry.get("title") or "").strip()
        if not title:
            continue
        lines.append(f'- {state}: "{title}"' if state else f'- "{title}"')
    return "\n".join(lines) or _NO_RUN_TITLES


def format_structural_hypothesis_prompt(
    sample_description: str,
    parsed_sample: dict,
    skill_context: str,
    hypothesis: str | None = None,
    run_titles: list | None = None,
    state_names: list | None = None,
    features: dict | None = None,
) -> str:
    """Format the prompt that asks the LLM to produce ranked structural
    hypotheses from the parsed sample and active skill bodies.

    The prompt is intentionally decoupled from the initial sample parse so
    that the LLM sees the concrete baseline model (not a free-form
    description) when reasoning about what might be missing.

    The user's stated ``hypothesis`` (if any) is surfaced as its own section
    so the LLM turns it into one or more top-ranked candidate changes rather
    than baking it into the baseline. ``run_titles`` — the data files'
    free-form header titles, passed only when ``USE_RUN_TITLE`` is enabled —
    gets the same treatment one trust level down, and is explicitly framed as
    weak evidence that may not override the description.

    ``state_names`` lists the run's measurement states. The parsed sample is a
    single flattened stack, so without them the prompt cannot express — let
    alone rank — a change that applies to one state and not another.

    ``features`` carries what the data show before any fit — today the critical
    edge — rendered as hints for choosing what to test, never as values.
    """
    sub = parsed_sample.get("substrate", {}) or {}
    amb = parsed_sample.get("ambient", {}) or {}
    layers = parsed_sample.get("layers", []) or []
    layer_str = (
        ", ".join(
            f"{l.get('name', '?')} (~{l.get('thickness', '?')} Å, SLD {l.get('sld', '?')})"
            for l in layers
        )
        or "(none)"
    )
    return STRUCTURAL_HYPOTHESIS_PROMPT.format(
        domain_knowledge=domain_knowledge(skill_context),
        sample_description=sample_description or "(not provided)",
        substrate=f"{sub.get('name', '?')} (SLD {sub.get('sld', '?')})",
        layers=layer_str,
        ambient=f"{amb.get('name', '?')} (SLD {amb.get('sld', '?')})",
        back_reflection=parsed_sample.get("back_reflection", False),
        user_hypothesis=(hypothesis or "").strip() or "(none stated)",
        run_titles=_format_run_titles(run_titles),
        states_section=_format_states_section(state_names),
        data_hints=_format_data_hints(features),
    )


# ============================================================================
# FIT EVALUATION
# ============================================================================

FIT_EVALUATION_PROMPT = """You are evaluating the results of a neutron reflectivity fit.

## Domain Knowledge
{domain_knowledge}

## Sample Description
{sample_description}

## User's Hypothesis (if any)
{hypothesis}

## Fit Results
- χ² (chi-squared): {chi_squared:.3f}
- Method: {method}
- Converged: {converged}

## χ² / BIC Trajectory (iterations in order)
{trajectory}

## Per-File / Per-State Fit Quality (co-refinement)
{per_file_chi2}

## Best-fit Parameters
{parameters}

## Extracted Data Features
{features}

## Residual Fringe Analysis
{residual_analysis}

## Parameters at Range Boundaries
{boundary_hits}

## Model Complexity
{complexity_assessment}

## Ranked Structural Hypotheses
{structural_hypotheses}

## Task
Analyze the fit quality and determine:
1. Is this fit acceptable for the user's goals?
2. Are the fitted parameters physically reasonable?
3. Are there any issues or concerns?
4. What specific improvements could be made?

Use the trajectory and the hypothesis list to choose between a parameter
change and a structural change — follow the `structural-hypothesis-ranking`
skill. If parameter tweaks have stopped making meaningful progress and
there is a `pending` hypothesis, your suggestion should be to realize that
hypothesis (cite it by title). If a hypothesis was just `rejected` by the
BIC guardrail, do not re-propose it.

{user_hypothesis_scope}Only the data rule out a change the user's hypothesis
calls for: a fit that does not want it, with bounds that let it show. Do not
dismiss it, or propose removing it, because you infer the sample could not
contain it; the description may simply not say.
{run_mode}
Respond in JSON format:
{{
    "acceptable": <true/false - is this fit good enough to report?>,
    "quality_assessment": "<brief assessment: excellent/good/marginal/poor>",
    "issues": ["<list of specific issues identified>"],
    "suggestions": ["<list of actionable suggestions for improvement>"],
    "physical_concerns": ["<any physically unreasonable parameter values>"],
    "hypothesis_addressed": "<how well does this fit address the user's hypothesis, if any>",
{user_guidance_field}    "next_action": "<one of: 'parameter_tweak', 'structural_change', 'accept'>",
    "proposed_hypothesis_id": <id of the hypothesis to try next, or null if next_action != 'structural_change'>
}}

**Acceptance threshold: χ² ≤ {chi2_max}.**
A fit with χ² within this threshold should be marked "acceptable": true.
{chi2_floor}

Consider the sample description when evaluating if parameters make physical sense.

{user_criteria}
"""


_NOT_INTERACTIVE = """
This run is not interactive: no one will read this evaluation or answer a
question before the next step. Decide from the sample description, the
hypothesis and the data. When the user's hypothesis says what to try if the fit
is not acceptable, and it is not, do that now; do not wait to confirm a fact the
description and data do not give (whether the sample was cycled, for example).
A baseline the description calls expected that still fits badly is itself
evidence about the sample's state.
"""

# A staged hypothesis ("for the first model, do not include X yet") is shown
# verbatim at every evaluation; without this, evaluators read it as a standing ban.
_USER_HYPOTHESIS_SCOPE = """The first model has already been fitted. What the user's hypothesis says about
the first model (or what to start with) applied to that fit only and does not
limit later models.
"""

_USER_GUIDANCE_FIELD = '    "needs_user_guidance": <true/false - should we ask the user before proceeding?>,\n'


def _format_chi2_floor(chi2_min: float) -> str:
    """The acceptance-floor half of the threshold block (empty when disabled).

    The floor is not a second bar to clear — it is the point below which χ² stops
    being evidence about the structure at all, so the evaluator is told what to
    judge instead. ``chi2_min = 0`` (the documented off switch) must not render as
    "χ² < 0", hence the empty string.
    """
    if not chi2_min or chi2_min <= 0:
        return ""
    return (
        f"**Acceptance floor: χ² ≥ {chi2_min:g}.** Below it the threshold above "
        f"does not apply and your verdict alone decides. A reduced χ² that far "
        f"under 1 means the residuals are much smaller than the quoted "
        f"uncertainties — usually an overestimated dR column, or enough free "
        f"parameters to absorb the noise. Judge the error model and the "
        f"parameter count, not the χ² number: accept only if the uncertainties "
        f'are genuinely conservative, and otherwise say so in "issues".'
    )


def _format_residual_analysis(residual_analysis: Dict[str, Any] | None) -> str:
    """Format residual fringe analysis results for LLM prompts."""
    if not residual_analysis or not residual_analysis.get("has_residual_fringes"):
        return "  (no structured residual oscillations detected)"

    lines = []
    amp = residual_analysis.get("fringe_amplitude", 0)
    lines.append(f"  - Residual fringe amplitude (RMS): {amp:.3f}")
    lines.append(
        f"  - Number of residual fringes: {residual_analysis.get('n_residual_fringes', 0)}"
    )

    for i, t in enumerate(residual_analysis.get("unmodeled_thicknesses", [])):
        thick = t["thickness"]
        unc = t.get("uncertainty", thick * 0.2)
        conf = t.get("confidence", "low")
        method = t.get("method", "unknown")
        lines.append(
            f"  - **Unmodeled thickness {i + 1}**: ~{thick:.0f} ± {unc:.0f} Å "
            f"({conf} confidence, {method})"
        )

    lines.append("")
    lines.append(
        "  The residual (R_data / R_fit) shows periodic oscillations that the "
        "current model does not explain. These fringes indicate one or more "
        "layers are missing from the model. Consider adding a layer with the "
        "detected thickness."
    )
    return "\n".join(lines)


def _format_residual_section(
    residual_analysis: Dict[str, Any] | None,
    per_state_residual_analysis: Dict[str, Any] | None = None,
) -> str:
    """Render the "Residual Fringe Analysis" section for the LLM prompts.

    A multi-state co-refinement has no meaningful *aggregate* residual — each
    state has its own probe, its own ambient, and possibly its own structure —
    so evaluation analyses each state separately into
    ``per_state_residual_analysis`` and leaves the aggregate unset. Rendering
    the aggregate anyway told every multi-state run that no residual fringes
    were detected, which suppressed the single strongest piece of evidence for
    a missing layer. When the per-state dict is present it is therefore what
    the prompt shows, and the aggregate is ignored.

    The closing note names which states carry fringes, because *which* states
    is the whole diagnostic: fringes everywhere point at the shared template,
    fringes in a subset point at that subset — either its untied parameters or
    a genuine per-state structural difference.
    """
    if not per_state_residual_analysis:
        return _format_residual_analysis(residual_analysis)

    names = list(per_state_residual_analysis.keys())
    with_fringes = [
        n
        for n in names
        if (per_state_residual_analysis.get(n) or {}).get("has_residual_fringes")
    ]

    lines: list[str] = []
    for name in names:
        lines.append(f"  State `{name}`:")
        block = _format_residual_analysis(per_state_residual_analysis.get(name))
        lines.extend("  " + line for line in block.splitlines())

    lines.append("")
    if not with_fringes:
        lines.append("  No state shows structured residual oscillations.")
    elif len(with_fringes) == len(names):
        lines.append(
            "  EVERY state shows residual fringes, so the missing structure is "
            "most likely in the SHARED template — a layer absent from the model "
            "for all states."
        )
    else:
        affected = ", ".join(f"`{n}`" for n in with_fringes)
        clean = ", ".join(f"`{n}`" for n in names if n not in with_fringes)
        lines.append(
            f"  Residual fringes appear in {affected} but NOT in {clean}. That "
            f"asymmetry is evidence about those states specifically, and has two "
            f"candidate explanations: (a) their UNTIED parameters (per-state "
            f"ambient SLD, a swelling/annealing thickness) are off, or (b) the "
            f"states genuinely differ in STRUCTURE — a layer present in "
            f"{affected} and absent elsewhere. Do not assume (a): a fringe of a "
            f"definite thickness in one state alone is the signature of (b). A "
            f"structural hypothesis for this should be scoped to the affected "
            f"state(s) rather than applied to every state."
        )
    return "\n".join(lines)


def _format_boundary_hits(boundary_hits: list | None) -> str:
    """Format boundary-hit info for LLM prompts."""
    if not boundary_hits:
        return "  (no parameters at range boundaries)"

    lines = []
    for bh in boundary_hits:
        if bh.get("detected_by") == "uncertainty":
            # Worded differently on purpose. The value itself looks
            # comfortable, so a reader told only that it "hit its bound"
            # would look for a number that is not there and distrust the
            # rest of the report.
            unc = bh.get("uncertainty")
            spread = f" +/- {unc:.4f}" if isinstance(unc, (int, float)) else ""
            lines.append(
                f"  - **{bh['name']}**: value {bh['value']:.4f}{spread} is not "
                f"itself at a bound, but its uncertainty reaches the "
                f"{bh['bound_hit']} bound ({bh['bound_value']:.4f}), so the "
                f"range is constraining the answer. Range has been "
                f"auto-expanded for the next fit."
            )
        else:
            lines.append(
                f"  - **{bh['name']}**: value {bh['value']:.4f} hit "
                f"{bh['bound_hit']} bound ({bh['bound_value']:.4f}). "
                f"Range has been auto-expanded for the next fit."
            )
    lines.append("")
    lines.append(
        "  Parameters hitting their range boundaries may indicate the model "
        "needs wider bounds or a structural change. Consider whether the "
        "constrained parameter should be allowed a wider range, or whether "
        "the model structure itself should be revised."
    )
    return "\n".join(lines)


def _format_complexity_assessment(
    bic: float | None = None,
    best_bic: float | None = None,
    n_params: int = 0,
    n_layers: int = 0,
    posterior: Dict[str, Any] | None = None,
    comparison: Dict[str, Any] | None = None,
) -> str:
    """Format model complexity info (BIC, and the posterior evidence) for LLM prompts.

    *posterior* is the fit's DREAM summary (``FitResult["posterior"]``) and
    *comparison* the guardrail's ``model_comparison`` record; see
    ``docs/evidence.md``. Both are optional — a non-DREAM fit has neither.
    """
    if bic is None:
        return "  (not computed)"

    lines = [
        f"  - Layers: {n_layers}",
        f"  - Free parameters: {n_params}",
        f"  - BIC (Bayesian Information Criterion): {bic:.1f}",
    ]
    evidence_decides = (comparison or {}).get("criterion") == "evidence"
    if best_bic is not None:
        lines.append(f"  - Best BIC so far: {best_bic:.1f}")
        if bic > best_bic and not evidence_decides:
            lines.append(
                "  - **Current model is MORE complex than justified.** "
                "The simpler model with fewer layers had a better "
                "complexity-adjusted score. Prefer parameter adjustments "
                "over adding layers."
            )
    lines.extend(_format_posterior_lines(posterior, comparison))
    lines.append("")
    lines.append(
        "  BIC penalizes unnecessary model parameters. A lower BIC is better; "
        "it is computed for you, so do not try to evaluate the formula "
        "yourself. How much χ² improvement a new parameter has to buy depends "
        "on how well the model already fits: on a poor fit a small relative χ² "
        "improvement is a large absolute one and can justify a layer, while on "
        "an already-good fit it takes proportionally more. Judge the added "
        "structure on the physical evidence (residual structure, features, the "
        "hypothesis list) rather than on a fixed χ² threshold — and if BIC does "
        "regress, the guardrail reverts the change and marks the hypothesis "
        "rejected. BIC charges every parameter the same ½·ln n, which "
        "over-charges parameters the data barely constrain (a sub-resolution "
        "layer) and under-charges sharply constrained or strongly correlated "
        "ones. When this fit and the baseline both carry a trusted posterior "
        "evidence (a converged DREAM draw), the evidence decides instead; a BIC "
        "revert that the posterior evidence contests is recorded as "
        "inconclusive, not as a rejection."
    )
    return "\n".join(lines)


def _format_posterior_lines(
    posterior: Dict[str, Any] | None, comparison: Dict[str, Any] | None
) -> list:
    """The DREAM-posterior lines of the complexity assessment (may be empty)."""
    out: list = []
    if isinstance(posterior, dict):
        draw = posterior.get("draw") or {}
        rhat = draw.get("rhat_max")
        rhat_str = "∞" if draw.get("rhat_max_is_infinite") else _fmt_opt(rhat, ".2f")
        converged = (posterior.get("checks") or {}).get("converged")
        mixing = (
            "converged"
            if converged
            else f"NOT converged (split-R̂ max {rhat_str}, limit "
            f"{_fmt_opt((posterior.get('thresholds') or {}).get('rhat_max'), 'g')})"
        )
        d2k = posterior.get("best_mahalanobis2_per_param")
        centre = (
            "the best point sits where the posterior mass is"
            if (posterior.get("checks") or {}).get("best_central")
            else f"the best point is NOT representative of the posterior (D²/k = "
            f"{_fmt_opt(d2k, '.2f')})"
        )
        out.append(f"  - Posterior (DREAM draw): {mixing}; {centre}")
        p_d, k = posterior.get("p_d"), posterior.get("k")
        if p_d is not None and k:
            out.append(
                f"  - The data constrain about {p_d:.1f} of the {k} parameters (p_D)"
            )
        lz = posterior.get("log_evidence")
        if lz is not None:
            err = posterior.get("log_evidence_error")
            status = "trusted" if posterior.get("evidence_trusted") else "provisional"
            lz_str = f"{lz:.1f}" + (f" ± {err:.1f}" if err is not None else "")
            line = (
                f"  - Evidence: ln Z = {lz_str} nats "
                f"({posterior.get('log_evidence_method')}, {status})"
            )
            bic_err = posterior.get("bic_error")
            if bic_err is not None:
                line += (
                    f"; BIC implies {posterior.get('log_evidence_bic'):.1f}, so it "
                    f"{'over' if bic_err > 0 else 'under'}states this model's "
                    f"evidence by {abs(bic_err):.1f} nats"
                )
            out.append(line)
        weak = [
            n
            for n, o in (posterior.get("occam") or {}).items()
            if o is not None and o < 1.0
        ]
        if weak:
            out.append(
                "  - Barely constrained (Occam factor < 1 nat, BIC charges "
                f"{_fmt_opt(posterior.get('occam_bic_per_param'), '.2f')}): "
                + ", ".join(weak)
            )
    if isinstance(comparison, dict):
        if comparison.get("criterion") == "evidence":
            line = (
                f"  - **The evidence decides this comparison** (both draws trusted): "
                f"Δln Z vs iteration {comparison.get('baseline_iteration')} = "
                f"{comparison['delta_log_evidence']:+.2f} ± {comparison['error']:.2f} "
                f"nats → {comparison['verdict']}"
            )
            if comparison.get("bic_agrees") is False:
                line += f" (BIC alone would have said {comparison.get('bic_verdict')})"
            out.append(line)
        else:
            prov = comparison.get("provisional_evidence")
            if isinstance(prov, dict):
                line = (
                    f"  - Provisional evidence against the BIC baseline: Δln Z = "
                    f"{prov['delta_log_evidence']:+.2f} ± {prov['error']:.2f} nats "
                    f"({prov['verdict']})"
                )
                if comparison.get("contested"):
                    line += (
                        " — it CONTESTS the BIC verdict, so the revert will be "
                        "recorded as inconclusive"
                    )
                out.append(line)
    return out


def _fmt_opt(value: Any, spec: str) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return format(value, spec)
    return "n/a"


def _format_per_file_chi2(per_file_results: list | None) -> str:
    """Format the per-file χ² breakdown for LLM prompts.

    Two different co-refinements land here and they mean opposite things, so
    the trailing note is chosen from the data rather than hardcoded: several
    files of ONE sample (spliced Q-segments, every structural parameter tied)
    versus several physical STATES (separate probes, only the tie set shared).
    Describing a multi-state fit as "Q-range segments ... all structural
    parameters are shared" told the evaluator the states could not differ.
    ``PerFileFitResult["state"]`` is what separates them, so it is also
    rendered — a bare file label leaves the evaluator unable to say which
    state fits badly.
    """
    if not per_file_results:
        return "  (single-file fit — not applicable)"

    state_names = {pf.get("state") for pf in per_file_results if pf.get("state")}
    multi_state = len(state_names) > 1

    lines = []
    for pf in per_file_results:
        chi2 = pf.get("chi_squared", float("inf"))
        label = pf.get("label", "?")
        st = pf.get("state")
        name = f"[{st}] {label}" if st else label
        lines.append(f"  - **{name}**: χ² = {chi2:.3f}")
    lines.append("")
    if multi_state:
        lines.append(
            "  These files belong to different physical STATES of the sample "
            "(solvent contrast, anneal step, applied potential, …), each with "
            "its own probe, ambient and intensity. Only the structural "
            "parameters in the model's tie set are shared across states; the "
            "rest vary per state, and a state may even carry its own layer "
            "stack. If one STATE fits much worse than the others, that is "
            "evidence about that state — its untied parameters, or a "
            "structural difference from the other states — not about a Q-range."
        )
    else:
        lines.append(
            "  The data was fit jointly across multiple Q-range segments. "
            "All structural parameters are shared; each file has its own "
            "intensity normalization. If one segment fits much worse than "
            "the others, focus suggestions on the Q-range where the fit is poor."
        )
    return "\n".join(lines)


def _format_trajectory(
    fit_history: list | None, chi2_current: float, bic_current: float | None
) -> str:
    """Format the χ² and BIC trajectory across past iterations.

    ``fit_history`` is the state's ``fit_results`` list (one entry per past
    fit). The *current* fit's χ²/BIC are appended as the last row.
    """
    lines = []
    for i, fr in enumerate(fit_history or []):
        chi2 = fr.get("chi_squared", float("inf"))
        bic = fr.get("bic")
        bic_str = f"BIC={bic:.1f}" if bic is not None else "BIC=?"
        lines.append(f"  - iter {i}: χ²={chi2:.3f}, {bic_str}")
    # Append current fit as a distinct line if it is not already the last
    # history entry (it usually is).
    if lines:
        return "\n".join(lines)
    bic_str = f"BIC={bic_current:.1f}" if bic_current is not None else "BIC=?"
    return f"  - iter 0: χ²={chi2_current:.3f}, {bic_str}"


def _format_structural_hypotheses(hypotheses: list | None) -> str:
    """Format the structural hypothesis list for LLM prompts."""
    if not hypotheses:
        return "  (no structural hypotheses enumerated at intake)"
    lines = []
    for h in hypotheses:
        status = h.get("status", "pending")
        iter_ = h.get("tried_in_iteration")
        iter_str = f", tried iter {iter_}" if iter_ is not None else ""
        lines.append(
            f"  - #{h.get('id', '?')} [{status}{iter_str}] **{h.get('title', '?')}** "
            f"(source: {h.get('skill_source', '?')})"
        )
        # Scope is identity, not decoration: #3 "add an oxide" and #3 "add an
        # oxide to the air state only" are different proposals, and the
        # evaluator picks one by id.
        scope = h.get("states")
        if scope:
            lines.append(
                "      applies to state(s): " + ", ".join(f"`{n}`" for n in scope)
            )
        if h.get("change"):
            lines.append(f"      change: {h['change']}")
        if h.get("rationale"):
            lines.append(f"      rationale: {h['rationale']}")
        if h.get("notes"):
            lines.append(f"      notes: {h['notes']}")
    return "\n".join(lines)


def _structural_skeleton(model: dict | None) -> dict:
    """Compact structural view of a model for baseline diffing/display.

    Keeps only the layer stack / materials (substrate, layers, ambient,
    geometry) and per-state structure overrides — that is what a "rewind to
    baseline" decision turns on. Drops fitting runtime (loaded Q/R/dR data
    arrays inside ``states[*].data_files``) and post-fit snapshots so the
    serialized form stays small.
    """
    if not isinstance(model, dict):
        return {}
    skel = {
        k: model.get(k)
        for k in ("substrate", "layers", "ambient", "back_reflection")
        if k in model
    }
    states = model.get("states")
    if states:
        st_list = []
        for st in states:
            st_skel: dict = {"name": st.get("name")}
            for k in ("ambient", "substrate", "layers"):
                if st.get(k) is not None:
                    st_skel[k] = st.get(k)
            st_list.append(st_skel)
        skel["states"] = st_list
    return skel


def _format_baseline_model_section(
    baseline_model: dict | None, current_model: dict | None
) -> str:
    """Render the baseline (intake) model block, or "" when not useful.

    Shown only once the working model has structurally diverged from the
    intake baseline — that is exactly when a "rewind" is meaningful. While the
    two are identical (early iterations) the section is omitted to keep the
    prompt lean.
    """
    if not baseline_model:
        return ""
    import json

    base_skel = _structural_skeleton(baseline_model)
    cur_skel = _structural_skeleton(current_model)
    if not base_skel or base_skel == cur_skel:
        return ""
    return (
        "\n## Baseline (Intake) Model — structural skeleton\n"
        "This is the clean structure first built at intake, before any "
        "refinement added or inflated layers. When you realize a "
        "*reinterpretation* hypothesis (see Rule 13), rebuild from THIS "
        "skeleton, not from the Current Model above.\n"
        "```json\n" + json.dumps(base_skel, indent=2) + "\n```\n"
    )


def format_fit_evaluation_prompt(
    sample_description: str,
    hypothesis: str | None,
    chi_squared: float,
    method: str,
    converged: bool,
    parameters: Dict[str, float],
    features: Dict[str, Any],
    chi2_max: float = 5.0,
    chi2_min: float = 0.0,
    user_criteria: str = "",
    residual_analysis: Dict[str, Any] | None = None,
    boundary_hits: list | None = None,
    bic: float | None = None,
    best_bic: float | None = None,
    n_params: int = 0,
    n_layers: int = 0,
    skill_context: str = "",
    per_file_results: list | None = None,
    fit_history: list | None = None,
    structural_hypotheses: list | None = None,
    per_state_residual_analysis: Dict[str, Any] | None = None,
    posterior: Dict[str, Any] | None = None,
    model_comparison: Dict[str, Any] | None = None,
    interactive: bool = False,
) -> str:
    """
    Format the fit evaluation prompt.

    Args:
        sample_description: Original sample description from user
        hypothesis: User's hypothesis (if any)
        chi_squared: Fit chi-squared value
        method: Fitting method used
        converged: Whether fit converged
        parameters: Best-fit parameter values
        features: Extracted physics features
        chi2_max: χ² acceptance threshold (from ``CHI2_MAX`` env var)
        chi2_min: χ² acceptance floor (from ``CHI2_MIN``); ``0`` renders no floor
        user_criteria: Formatted user-defined evaluation criteria
        per_state_residual_analysis: Per-state fringe analyses for a
            multi-state co-refinement. When given it replaces
            *residual_analysis* in the rendered section, which is otherwise
            unset for those runs (see :func:`_format_residual_section`).
        posterior: The fit's DREAM posterior summary, when it has one.
        model_comparison: The complexity guardrail's comparison record.

    Returns:
        Formatted prompt string
    """
    # Format parameters as readable string
    param_lines = []
    for name, value in parameters.items():
        param_lines.append(f"  - {name}: {value:.4f}")
    params_str = "\n".join(param_lines) if param_lines else "  (no parameters)"

    # Format features as readable string
    feature_lines = []
    if features:
        if features.get("estimated_total_thickness"):
            feature_lines.append(
                f"  - Estimated thickness: {features['estimated_total_thickness']:.1f} Å"
            )
        if features.get("estimated_roughness"):
            feature_lines.append(
                f"  - Estimated roughness: {features['estimated_roughness']:.1f} Å"
            )
        if features.get("estimated_n_layers"):
            feature_lines.append(
                f"  - Estimated layers: {features['estimated_n_layers']}"
            )
        if features.get("critical_edges"):
            for edge in features["critical_edges"][:2]:
                feature_lines.append(
                    f"  - Critical edge: {format_critical_edge_line(edge)}"
                )
    features_str = (
        "\n".join(feature_lines) if feature_lines else "  (no features extracted)"
    )

    return FIT_EVALUATION_PROMPT.format(
        sample_description=sample_description or "(not provided)",
        hypothesis=hypothesis or "(none)",
        chi_squared=chi_squared,
        method=method,
        converged="Yes" if converged else "No",
        parameters=params_str,
        features=features_str,
        chi2_max=chi2_max,
        chi2_floor=_format_chi2_floor(chi2_min),
        user_criteria=user_criteria,
        residual_analysis=_format_residual_section(
            residual_analysis, per_state_residual_analysis
        ),
        boundary_hits=_format_boundary_hits(boundary_hits),
        complexity_assessment=_format_complexity_assessment(
            bic=bic,
            best_bic=best_bic,
            n_params=n_params,
            n_layers=n_layers,
            posterior=posterior,
            comparison=model_comparison,
        ),
        domain_knowledge=domain_knowledge(skill_context),
        per_file_chi2=_format_per_file_chi2(per_file_results),
        trajectory=_format_trajectory(fit_history, chi_squared, bic),
        structural_hypotheses=_format_structural_hypotheses(structural_hypotheses),
        user_hypothesis_scope=_USER_HYPOTHESIS_SCOPE if hypothesis else "",
        # Only an interactive run has someone to ask; a batch run is told so, and
        # is not offered a question nobody will answer.
        run_mode="" if interactive else _NOT_INTERACTIVE,
        user_guidance_field=_USER_GUIDANCE_FIELD if interactive else "",
    )


# ============================================================================
# HYPOTHESIS REVISION (evaluation proposes new hypotheses + re-ranks)
# ============================================================================

HYPOTHESIS_REVISION_PROMPT = """You are revising the ranked list of candidate structural changes for a neutron reflectivity fit, partway through the refinement loop.

The baseline fit has not yet reached the acceptance threshold. New evidence has
accumulated since the hypotheses were first enumerated at intake — residual
structure, parameters pinned at bounds, the χ²/BIC trajectory, and the
evaluator's concerns. Reconsider the list in light of that evidence and the
(possibly newly-activated) domain skills below.

## Domain Knowledge (active skills, refreshed)
{domain_knowledge}

## Sample Description
{sample_description}

## Current Model (JSON)
```json
{current_model_json}
```

## Measurement States (co-refinement)
{states_section}

## χ² / BIC Trajectory (iterations in order)
{trajectory}

## Residual Fringe Analysis
{residual_analysis}

## Parameters at Range Boundaries
{boundary_hits}

## Evaluator's Concerns
{concerns}

## What the Data Show (hints, not measurements)
{data_hints}

## Existing Ranked Hypotheses
{structural_hypotheses}

## Task
Following the `structural-hypothesis-ranking` skill:

1. Propose any NEW structural hypotheses that the accumulated evidence now
   justifies and that are NOT already covered by an existing entry above. For
   example: residual fringes of a characteristic thickness imply a missing
   layer; an artifact in the data may point to a phenomenon whose skill only
   became relevant once observed. Cite the motivating skill in `rationale` and
   give a concrete `change` (insertion point, thickness/SLD/roughness ranges).
   Do NOT duplicate an existing hypothesis. Return an empty list if nothing new
   is warranted.

   When more than one state is listed above, set `states` to scope a hypothesis
   to the states it applies to (`[]` or omitted = every state, the shared
   template). Evidence that is confined to a subset of states — residual
   fringes in one state only, a boundary hit on one state's untied parameter —
   supports a hypothesis scoped to that subset: the states may genuinely differ
   in structure (a layer present in some and absent in others), which is a
   change the shared template cannot express. Evidence present in every state
   belongs in the template, unscoped. A scoped and an unscoped version of the
   same edit are two distinct hypotheses; propose the one the evidence supports,
   not both.

   Do not propose undoing a user hypothesis (source "user") because you infer
   the sample could not contain what it adds; only the data rule it out.

2. Re-rank ALL live hypotheses — the existing `pending`/`tried` ones plus your
   new ones — by current expected value, best first. Do NOT resurrect or list
   `rejected` hypotheses. Reference existing hypotheses by their integer `id`;
   reference your new hypotheses by `"new1"`, `"new2"`, … matching their
   1-based position in `new_hypotheses`.

Respond with ONLY a JSON object:

```json
{{
  "new_hypotheses": [
    {{
      "title": "Add SEI layer on Li",
      "rationale": "sei-layer-analysis: residual fringes at ~40 Å in a cycled cell imply a solid-electrolyte interphase",
      "change": "insert a 30-60 Å SEI layer (SLD 0.5-2.0) between Li and electrolyte, roughness 5-20 Å",
      "skill_source": "sei-layer-analysis",
      "states": []
    }}
  ],
  "ranking": ["new1", 3, 1, 2]
}}
```

Output ONLY the JSON object, no markdown fences, no other text.
"""


def format_hypothesis_revision_prompt(
    sample_description: str,
    current_model: dict,
    skill_context: str,
    structural_hypotheses: list,
    fit_history: list,
    chi_squared: float,
    bic: float | None = None,
    residual_analysis: Dict[str, Any] | None = None,
    boundary_hits: list | None = None,
    concerns: list | None = None,
    per_state_residual_analysis: Dict[str, Any] | None = None,
    state_names: list | None = None,
    features: dict | None = None,
) -> str:
    """Format the prompt that asks the LLM to propose new hypotheses and re-rank.

    Reuses the same section formatters as the fit-evaluation prompt so the
    trajectory, residual, boundary, and hypothesis-list views are consistent
    across the two evaluation-time LLM calls.
    """
    import json

    model_for_prompt = {
        k: v
        for k, v in (current_model or {}).items()
        if k not in ("fitted_parameters", "fitted_uncertainties")
    }
    current_model_json = json.dumps(model_for_prompt, indent=2)

    concerns_str = (
        "\n".join(f"  - {c}" for c in concerns) if concerns else "  (none reported)"
    )

    return HYPOTHESIS_REVISION_PROMPT.format(
        domain_knowledge=domain_knowledge(skill_context),
        sample_description=sample_description or "(not provided)",
        current_model_json=current_model_json,
        trajectory=_format_trajectory(fit_history, chi_squared, bic),
        residual_analysis=_format_residual_section(
            residual_analysis, per_state_residual_analysis
        ),
        boundary_hits=_format_boundary_hits(boundary_hits),
        concerns=concerns_str,
        structural_hypotheses=_format_structural_hypotheses(structural_hypotheses),
        states_section=_format_states_section(state_names),
        data_hints=_format_data_hints(features),
    )


# ============================================================================
# MODEL REFINEMENT (LLM regenerates the full model script)
# ============================================================================

MODEL_REFINEMENT_PROMPT = """You are refining a neutron reflectivity model (refl1d script) that did not fit well enough.

## Domain Knowledge
{domain_knowledge}

## Sample Description
{sample_description}

## Current Model Script
```python
{current_model}
```

## Fit Results
- χ² (chi-squared): {chi_squared:.3f}
- Method: {method}
- Converged: {converged}

## Best-fit Parameters (from fitting)
{parameters}

## Issues Identified
{issues}

## Suggestions for Improvement
{suggestions}

## Physics Features from Data
{features}

## Residual Fringe Analysis
{residual_analysis}

## Task
Generate an IMPROVED refl1d model script that addresses the issues above.
You must output a COMPLETE, valid refl1d Python script (not a partial edit).

Rules:
1. Keep the same data file path and probe loading.
2. You may add layers, remove layers, change materials, adjust SLD values, change parameter bounds, or add constraints.
3. If parameters are hitting their bounds, widen those bounds — never for a value the user asked to hold fixed.
4. If there are systematic residuals, consider adding an interface layer or adjusting the model structure.
5. Use the best-fit parameter values as starting points for the refined model where they are physically reasonable.
6. Always include `probe.intensity.range(...)` for normalization.
7. The script must end with `experiment = Experiment(probe=probe, sample=sample)` and `problem = FitProblem(experiment)`.
8. NEVER change the fitting engine/method. The fitting method is chosen by the workflow — focus only on the model.
9. NEVER change the back-reflection/measurement geometry. If the current model uses `back_reflectivity(...)` or `back_absorption(...)`, you MUST keep it. Do NOT reverse the layer order or swap the fronting/backing media.
10. NEVER change error bars, resolution, or Q-range — these are experimental parameters.
11. Apply all domain-specific rules from the domain knowledge in the system message.

{user_constraints}

IMPORTANT: If user feedback is provided below, it takes absolute priority over
any of the rules above.  The user is the domain expert — follow their
instructions even if they contradict a default rule.

Output ONLY the Python script, no markdown fences, no explanation — just the script itself.
"""


def format_model_refinement_prompt(
    current_model: str,
    sample_description: str,
    fit_result: dict,
    features: dict,
    user_constraints: str = "",
    user_feedback: str | None = None,
    skill_context: str = "",
) -> str:
    """
    Format the model refinement prompt for the LLM.

    Args:
        current_model: Current refl1d model script
        sample_description: Original sample description from user
        fit_result: Latest fit result dict (chi2, parameters, issues, suggestions)
        features: Extracted physics features
        user_constraints: Formatted user-defined model constraints
        user_feedback: Optional text feedback from the interactive user session

    Returns:
        Formatted prompt string
    """
    # Format parameters
    params = fit_result.get("parameters", {})
    param_lines = [f"  - {name}: {value:.4f}" for name, value in params.items()]
    params_str = "\n".join(param_lines) if param_lines else "  (no parameters)"

    # Format issues
    issues = fit_result.get("issues", [])
    issues_str = "\n".join(f"  - {issue}" for issue in issues) if issues else "  (none)"

    # Format suggestions
    suggestions = fit_result.get("suggestions", [])
    suggestions_str = (
        "\n".join(f"  - {s}" for s in suggestions) if suggestions else "  (none)"
    )

    # Format features
    feature_lines = []
    if features:
        if features.get("estimated_total_thickness"):
            feature_lines.append(
                f"  - Estimated thickness: {features['estimated_total_thickness']:.1f} Å"
            )
        if features.get("estimated_roughness"):
            feature_lines.append(
                f"  - Estimated roughness: {features['estimated_roughness']:.1f} Å"
            )
        if features.get("estimated_n_layers"):
            feature_lines.append(
                f"  - Estimated layers: {features['estimated_n_layers']}"
            )
        if features.get("critical_edges"):
            for edge in features["critical_edges"][:2]:
                feature_lines.append(
                    f"  - Critical edge: {format_critical_edge_line(edge)}"
                )
    features_str = "\n".join(feature_lines) if feature_lines else "  (no features)"

    # Format user feedback (interactive mode)
    feedback_section = ""
    if user_feedback:
        feedback_section = (
            "\n## User Feedback (from the scientist running this analysis)\n"
            f"{user_feedback}\n\n"
            "IMPORTANT: The user's feedback above is authoritative. Follow it "
            "even if it conflicts with any of the numbered rules above. The "
            "user is the domain expert and their instructions override all "
            "default constraints.\n"
        )

    return (
        MODEL_REFINEMENT_PROMPT.format(
            sample_description=sample_description or "(not provided)",
            current_model=current_model,
            chi_squared=fit_result.get("chi_squared", float("inf")),
            method=fit_result.get("method", "unknown"),
            converged="Yes" if fit_result.get("converged", False) else "No",
            parameters=params_str,
            issues=issues_str,
            suggestions=suggestions_str,
            features=features_str,
            user_constraints=user_constraints,
            residual_analysis=_format_residual_analysis(
                fit_result.get("residual_analysis")
            ),
            domain_knowledge=domain_knowledge(skill_context),
        )
        + feedback_section
    )


# ============================================================================
# MODEL REFINEMENT — JSON-based  (new)
# ============================================================================

MODEL_REFINEMENT_JSON_PROMPT = """You are refining a neutron reflectivity model that did not fit well enough.

## Domain Knowledge
{domain_knowledge}

## Sample Description
{sample_description}

## Current Model (JSON)
```json
{current_model_json}
```

## Fit Results
- χ² (chi-squared): {chi_squared:.3f}
- Method: {method}
- Converged: {converged}

## Best-fit Parameters (from fitting)
{parameters}

## Issues Identified
{issues}

## Suggestions for Improvement
{suggestions}

## Physics Features from Data
{features}

## Residual Fringe Analysis
{residual_analysis}

## Ranked Structural Hypotheses
{structural_hypotheses}
{baseline_model_section}
## Evaluator's Chosen Next Action
- `next_action`: {next_action}
- `proposed_hypothesis_id`: {proposed_hypothesis_id}

## Task
Generate an IMPROVED model definition that addresses the issues above.
You must output a COMPLETE, valid JSON object matching this schema:

```json
{{
  "substrate": {{
    "name": "material name",
    "sld": <SLD value>,
    "roughness": <roughness Å>,
    "roughness_max": <max roughness Å>,
    "roughness_fixed": <true if the substrate roughness is held constant — see rule 3a; otherwise omit>
  }},
  "layers": [
    {{
      "name": "material name",
      "sld": <SLD value>,
      "sld_min": <minimum SLD>,
      "sld_max": <maximum SLD>,
      "sld_fixed": <true if this SLD is held constant and not fitted — see rule 3a; otherwise omit>,
      "thickness": <thickness Å>,
      "thickness_min": <min thickness Å>,
      "thickness_max": <max thickness Å>,
      "thickness_fixed": <true if this thickness is held constant — see rule 3a; otherwise omit>,
      "roughness": <roughness Å>,
      "roughness_min": <min roughness Å — omit unless the interface needs one>,
      "roughness_max": <max roughness Å>,
      "roughness_fixed": <true if this roughness is held constant — see rule 3a; otherwise omit>,
      "roughness_tie": {{"fraction_max": <≤ 0.5>}}
    }}
  ],
  "ambient": {{
    "name": "material name",
    "sld": <SLD value>,
    "sld_min": <minimum SLD if constrained, otherwise omit>,
    "sld_max": <maximum SLD if constrained, otherwise omit>,
    "sld_fixed": <true if the ambient SLD is held constant — see rule 3a; otherwise omit>
  }},
  "constraints": ["list of constraints"],
  "back_reflection": <true/false>,
  "data_file": "{data_file}",
  "intensity": {{
    "value": <starting intensity>,
    "min": <min intensity>,
    "max": <max intensity>,
    "fixed": <true/false>
  }},
  "sample_broadening": {{
    "enabled": <true/false>,
    "min": <min broadening in degrees, default 0.0>,
    "max": <max broadening in degrees, default 0.5>
  }},
  "theta_offset": {{
    "enabled": <true/false>,
    "min": <min offset in degrees, default -0.02>,
    "max": <max offset in degrees, default 0.02>
  }},
  "background": {{
    "enabled": <true/false>,
    "min": <min background, default 0.0>,
    "max": <max background, default 1e-5>
  }},
  "tie_rationale": "<why the cross-state ties changed, or stayed; see rule 12b. Omit for a single-state model or when no state-scoped change was made>"
}}
```

Layers are listed from substrate to ambient (closest to substrate first).

Rules:
1. NEVER change data_file or back_reflection — these are set by the experiment.
2. You may add layers, remove layers, change materials, adjust SLD values, or change parameter bounds.
3. If parameters are hitting their bounds, widen those bounds (sld_min/sld_max, thickness_min/thickness_max)
    — but NEVER for a parameter that is held constant (rule 3a).
3a. HELD CONSTANTS. A parameter is held when its flag is true (`sld_fixed`,
    `thickness_fixed`, `roughness_fixed` — every parameter the same way) or its
    window has min equal to max. It is set to its
    value and is NOT a fit parameter: it does not appear among the fitted
    parameters and cannot be "hitting a bound". These are values the user
    declared known ("the copper is bulk copper, fix it"). Copy every one from
    the current model UNCHANGED — value, window and flag — and do not widen,
    release or re-centre it. One declared in the starting model is re-applied
    after your edit regardless, so changing it only wastes the iteration; if the
    fit is poor, the cause is elsewhere in the structure. Do not add a flag of
    your own to stabilise a fit: set one only when the user's description or
    feedback says that value is known.
4. If there are systematic residuals, consider adding a layer.
4a. `roughness_min` is OPTIONAL and should be OMITTED unless you mean it. Omitted,
    a 5 Å floor applies — and that floor YIELDS to a smaller `roughness` you
    declare, because a default must not override a stated value. So an interface
    you believe is chemically sharp needs only `"roughness": 2` and no
    `roughness_min`; writing `"roughness_min": 5` would pin it at 5 Å and no
    later iteration could get below. Declare it only to raise a floor you can
    justify — an interface known to be at least this rough — in which case a
    smaller `roughness` is clamped up to it and the contradiction is logged.
4b. `roughness_tie` is OPTIONAL and should be OMITTED for normal layers. Add it
    only when an issue reports a non-physical SLD-profile excursion (an
    erf-tail artifact — the profile dipping below or overshooting above the
    range its bounding materials can produce) AND you intend the affected slab
    as a real discrete layer: then set `"roughness_tie": {{"fraction_max": 0.5}}`
    on that layer so its interface is fit as σ = fraction × thickness and can
    never outgrow the layer. If instead the diffuse transition is physically
    intended, leave roughness free and treat those slabs as a profile
    parametrization (do not add roughness_tie). Never add it to a layer whose
    roughness is held (rule 3a): the held value wins and the tie is discarded.
5. Use best-fit parameter values as starting points where physically reasonable.
6. Unless the data is stated as perfectly normalized, keep intensity varying (fixed: false).
7. Apply all domain-specific rules from the domain knowledge in the system message.
8. sample_broadening and theta_offset only work with angle-based probes (multi-segment data with theta info). Only set "enabled": true when angle info is available and the fit quality warrants it. These give each segment independent resolution/alignment corrections.
9. When sample_broadening or theta_offset are already enabled and hitting bounds, widen their ranges.
9b. background fits a constant incoherent background (works with any data). Only enable it if the user asked for it or if the high-Q residuals plateau above the model (a sign of unmodelled background). When enabled it is tied across each state's data files.
10. If the evaluator's `next_action` is `structural_change`, realize the
    specified hypothesis (`proposed_hypothesis_id`) exactly as described in
    its `change` field — insert/remove the layer at the correct position
    with the suggested bounds. Also return an updated `structural_hypotheses`
    list: mark that hypothesis with `status: "tried"` and stamp
    `tried_in_iteration` with the current iteration. Preserve all other
    hypotheses and their statuses verbatim.
11. If `next_action` is `parameter_tweak`, keep the layer stack unchanged
    and adjust only bounds/starting values. Return the `structural_hypotheses`
    list unchanged.
12. Multi-state co-refinement (sample != structure): if the model has a
    top-level `states` array, the top-level `layers`/`substrate` is the shared
    TEMPLATE. A single state may have a DIFFERENT structure (e.g. "the H2O
    state has no oxide"). To make one state differ, set that state's own
    complete `layers` array (and `substrate` if it differs) inside its entry of
    `states`, e.g. `{{"name": "H2O", ..., "layers": [<that state's full stack>]}}`.
    Leave the other states without a `layers` key so they keep inheriting the
    template. This works in BOTH directions:
    - REMOVING a layer from one state: give that state a `layers` array equal
      to the template minus that layer.
    - ADDING a layer to one state only: give that state a `layers` array equal
      to the template PLUS the new layer, at the right position. Do NOT add it
      to the top-level template and then strip it from every other state, and
      do NOT add it to the template when only one state needs it — either way
      changes states the evidence did not implicate.
    Edit the state's own `layers`, NOT the top-level template (which would
    change every state). A layer that exists in only ONE state is fit
    independently there, as it must be: there is nothing in another state to
    tie it to.
12b. RECONSIDER THE TIES WHENEVER YOU MAKE A STATE-SCOPED STRUCTURAL CHANGE.
    Mechanically nothing breaks — a tie naming a layer a state does not have is
    simply not applied there, so no edit is REQUIRED. But the ties on the
    layers ADJACENT to your change may now be tying quantities that are no
    longer the same quantity, which is a modelling error that χ² will happily
    hide. Check both of these and act:
    - INTERFACE SEMANTICS. `<layer>.interface` is the roughness of that
      layer's boundary with whatever sits ON TOP of it. Inserting a layer in
      one state only changes what that boundary IS there (Cu/CuO in one state,
      Cu/ambient in the other). Tying it forces one number onto two physically
      different interfaces. Untie the interface of the layer directly beneath
      the inserted (or removed) layer — add `"<layer>.interface"` to
      `unshared_parameters` — unless you can say why the two interfaces should
      still be identical.
    - CONVERSION / CONSUMPTION. If the new layer FORMS OUT OF the layer below
      it (a native oxide consuming the metal, an SEI consuming lithium,
      solvent swelling a dry film), that layer's thickness and/or SLD is no
      longer the same in both states either — untie `<layer>.thickness` (and
      `.material.rho` if the material itself is altered) too. If the new layer
      is merely DEPOSITED ON TOP, leave them tied.
    Do NOT untie more than this. Every untied parameter is one more free
    parameter in every state, paid for in BIC, and the whole point of a
    co-refinement is the parameters that ARE shared.
    Whenever you change `shared_parameters`/`unshared_parameters`, or make a
    change scoped to a subset of states, you MUST also return a top-level
    `"tie_rationale"`: one or two plain sentences naming which ties you changed
    (or deliberately left alone) and the physical reason. This is recorded in
    the run transcript so a scientist can audit the decision.
13. REWIND FOR REINTERPRETATION HYPOTHESES. Some hypotheses REINTERPRET an
    existing material rather than add structure — most importantly "the ambient
    solvent/electrolyte is actually deuterated" (its SLD is ~0 in the current
    model, but the data wants a high-SLD medium). Such a reinterpretation is
    MUTUALLY EXCLUSIVE with a speculative layer — or an inflated thickness/SLD —
    that an earlier hypothesis added to explain the SAME data feature (e.g. a
    critical edge / strong low-Q upturn, a layer SLD pinned toward the ambient,
    a thickness driven to ~2x its nominal value). When `next_action` is
    `structural_change` and the chosen hypothesis is such a reinterpretation,
    START FROM THE BASELINE (INTAKE) MODEL shown above — discard the speculative
    layers and inflated values accumulated by earlier hypotheses — and apply
    ONLY the reinterpretation (e.g. set the ambient to the deuterated SLD and
    let it vary over a wide range). Do NOT keep both explanations; prefer the
    simpler (lower-BIC) one. For ordinary ADDITIVE hypotheses (a genuinely
    missing layer), keep editing the Current Model as usual.

{user_constraints}

IMPORTANT: If user feedback is provided below, it takes absolute priority over
any of the rules above.

Output ONLY the JSON object, no markdown fences, no explanation. The object
may include an optional top-level `structural_hypotheses` array (the updated
hypothesis list); if present, it must be the complete list.
"""


def format_model_refinement_prompt_json(
    current_model: dict,
    sample_description: str,
    fit_result: dict,
    features: dict,
    user_constraints: str = "",
    user_feedback: str | None = None,
    skill_context: str = "",
    structural_hypotheses: list | None = None,
    next_action: str | None = None,
    proposed_hypothesis_id: int | None = None,
    baseline_model: dict | None = None,
) -> str:
    """Format the JSON-based model refinement prompt for the LLM.

    Parameters
    ----------
    current_model
        A ``ModelDefinition`` dict.
    sample_description
        Original sample description from user.
    fit_result
        Latest fit result dict.
    features
        Extracted physics features.
    user_constraints
        Formatted user-defined model constraints.
    user_feedback
        Optional text feedback from the interactive user session.

    Returns
    -------
    str
        Formatted prompt string ready for LLM invocation.
    """
    import json

    # Format parameters
    params = fit_result.get("parameters", {})
    param_lines = [f"  - {name}: {value:.4f}" for name, value in params.items()]
    params_str = "\n".join(param_lines) if param_lines else "  (no parameters)"

    # Format issues
    issues = fit_result.get("issues", [])
    issues_str = "\n".join(f"  - {issue}" for issue in issues) if issues else "  (none)"

    # Format suggestions
    suggestions = fit_result.get("suggestions", [])
    suggestions_str = (
        "\n".join(f"  - {s}" for s in suggestions) if suggestions else "  (none)"
    )

    # Format features
    feature_lines = []
    if features:
        if features.get("estimated_total_thickness"):
            feature_lines.append(
                f"  - Estimated thickness: {features['estimated_total_thickness']:.1f} Å"
            )
        if features.get("estimated_roughness"):
            feature_lines.append(
                f"  - Estimated roughness: {features['estimated_roughness']:.1f} Å"
            )
        if features.get("estimated_n_layers"):
            feature_lines.append(
                f"  - Estimated layers: {features['estimated_n_layers']}"
            )
        if features.get("critical_edges"):
            for edge in features["critical_edges"][:2]:
                feature_lines.append(
                    f"  - Critical edge: {format_critical_edge_line(edge)}"
                )
    features_str = "\n".join(feature_lines) if feature_lines else "  (no features)"

    # Serialize current model (strip fitted params for cleaner prompt)
    model_for_prompt = {
        k: v
        for k, v in current_model.items()
        if k not in ("fitted_parameters", "fitted_uncertainties")
    }
    current_model_json = json.dumps(model_for_prompt, indent=2)

    data_file = current_model.get("data_file", "")

    # Format user feedback
    feedback_section = ""
    if user_feedback:
        feedback_section = (
            "\n## User Feedback (from the scientist running this analysis)\n"
            f"{user_feedback}\n\n"
            "IMPORTANT: The user's feedback above is authoritative. Follow it "
            "even if it conflicts with any of the numbered rules above. The "
            "user is the domain expert and their instructions override all "
            "default constraints.\n"
        )

    return (
        MODEL_REFINEMENT_JSON_PROMPT.format(
            sample_description=sample_description or "(not provided)",
            current_model_json=current_model_json,
            chi_squared=fit_result.get("chi_squared", float("inf")),
            method=fit_result.get("method", "unknown"),
            converged="Yes" if fit_result.get("converged", False) else "No",
            parameters=params_str,
            issues=issues_str,
            suggestions=suggestions_str,
            features=features_str,
            data_file=data_file,
            user_constraints=user_constraints,
            residual_analysis=_format_residual_section(
                fit_result.get("residual_analysis"),
                fit_result.get("per_state_residual_analysis"),
            ),
            domain_knowledge=domain_knowledge(skill_context),
            structural_hypotheses=_format_structural_hypotheses(structural_hypotheses),
            baseline_model_section=_format_baseline_model_section(
                baseline_model, current_model
            ),
            next_action=next_action or "parameter_tweak",
            proposed_hypothesis_id=(
                proposed_hypothesis_id if proposed_hypothesis_id is not None else "null"
            ),
        )
        + feedback_section
    )


def format_cross_state_ties_prompt(
    sample_description: str, tieable_params: list
) -> str:
    """Prompt to extract per-state (unshared) parameters from a free-text description.

    In a multi-state co-refinement every structural parameter below is SHARED
    (tied to one fitted value) across all states by default. The user's sample
    description may say that some parameters should instead vary independently
    per state (e.g. a surface oxide that differs between an in-air state and an
    in-electrolyte state). The LLM maps that wording onto the dotted parameter
    names and returns the ones to leave UNshared.
    """
    params_block = "\n".join(f"  - {p}" for p in tieable_params)
    return (
        "You are configuring a multi-state neutron-reflectometry co-refinement.\n\n"
        "By default, every structural parameter listed below is SHARED (tied to a "
        "single fitted value) across all states. The sample description may say that "
        "certain parameters should NOT be shared — i.e. they vary independently per "
        "state.\n\n"
        "Sample description:\n"
        f'"""{sample_description}"""\n\n'
        'Tieable parameters — dotted "<layer>.<attr>" names; <attr> is one of '
        "`thickness`, `material.rho` (the SLD), or `interface` (the roughness):\n"
        f"{params_block}\n\n"
        "From the description ONLY, list the parameters that should NOT be shared "
        "across states. Map the user's wording onto the names above:\n"
        '  - "SLD" -> `.material.rho`; "thickness" -> `.thickness`; '
        '"interface"/"roughness" -> `.interface`.\n'
        '  - Match layer names case-insensitively (e.g. "copper oxide" -> a layer '
        'named "Cu oxide").\n'
        "Only include names that appear in the list above. If the description does "
        "not call out any per-state (unshared) parameters, return an empty list.\n\n"
        "Respond with ONLY a JSON object, no prose:\n"
        '{"unshared_parameters": ["<layer>.<attr>", ...]}'
    )


def format_per_state_structure_prompt(
    sample_description: str, state_names: list, template_layers: list
) -> str:
    """Prompt to extract per-state STRUCTURE differences from the description.

    In a multi-state co-refinement the states share a template layer stack by
    default, but the SAMPLE CAN DIFFER per state — a layer may be present in one
    state and absent in another ("sample != structure"), e.g. a surface oxide in
    air but not in electrolyte. The LLM lists, per state, which template layers
    are ABSENT.
    """
    states_block = "\n".join(f"  - {n}" for n in state_names)
    layers_block = "\n".join(f"  - {n}" for n in template_layers)
    return (
        "You are configuring a multi-state neutron-reflectometry co-refinement.\n\n"
        "All states share the template layer stack below by default, but the SAMPLE "
        "CAN DIFFER from state to state — a layer may be PRESENT in one state and "
        "ABSENT in another (sample != structure). For example a surface oxide may exist "
        "in an in-air state but not in an in-electrolyte state.\n\n"
        "Sample description:\n"
        f'"""{sample_description}"""\n\n'
        f"States:\n{states_block}\n\n"
        f"Template layers (the shared default stack):\n{layers_block}\n\n"
        "From the description ONLY, for each state list the template layers that are "
        "ABSENT in that state. Match layer names case-insensitively to the template "
        "names above (e.g. 'copper oxide' -> 'Cu oxide'). If the description does not "
        "say a state lacks a layer, return an empty list for it.\n\n"
        "Respond with ONLY a JSON object mapping state name to absent layer names:\n"
        '{"per_state_absent": {"<state name>": ["<layer name>", ...], ...}}'
    )
