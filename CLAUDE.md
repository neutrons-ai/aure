# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

AuRE (Automated Reflectivity Evaluator) is an LLM-driven agent that fits neutron / X-ray reflectivity data with [Refl1D](https://refl1d.readthedocs.io). It accepts a raw data file plus a plain-English sample description and produces a fitted layer model. The orchestration layer is a hand-written state machine ([src/aure/workflow/runner.py](src/aure/workflow/runner.py)) — no external graph framework; LangChain is used only for the LLM calls. The science (probe loading, model building, optimization, χ²/BIC) is delegated to refl1d/bumps.

The longest-form design rationale lives in [docs/approach.md](docs/approach.md) — read it before making architectural changes to the workflow. When a change turns up an unrelated defect, record it (an issue, a `TODO` at the site) rather than growing the change to cover it: a fix that also repairs everything it touched on the way is not reviewable.

## Environment & install

- Python ≥ 3.10 (CI runs 3.10 and 3.12). Source layout (`src/aure`), installed editable.
- Standard dev setup:
  ```bash
  python -m venv .venv && source .venv/bin/activate
  pip install -e ".[dev]"           # add ,export as needed
  ```
- LLM config is read from environment / `.env` (`LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_TIMEOUT`, `FIT_METHOD`, …). See [.env.example](.env.example) for the full list. Provider dispatch is in [src/aure/llm/providers/](src/aure/llm/providers/); `aure check-llm` validates the live config.

## Commands

- Tests: `pytest tests/` (config in `pyproject.toml` adds `--cov=aure` and an html coverage report). Single test: `pytest tests/test_workflow.py::test_name -v`.
- Lint/format: ruff is wired via pre-commit (`ruff-check --fix --ignore=E741,E402` then `ruff-format`). Install hooks with `pre-commit install`; run on demand with `pre-commit run --all-files`. Other hooks: yamllint, taplo (TOML), gitleaks.
- CLI entry point: `aure …` (defined in `[project.scripts]` → `aure.cli:main`). Top-level commands: `analyze`, `prepare`, `batch`, `resume`, `checkpoints`, `inspect-checkpoint`, `import-refl1d`, `serve` / `interactive`, `check-llm`. Full reference is in [README.md](README.md).
- Validation against expert reference fits lives in a separate repository, `aure-validation`, not here. It runs `aure analyze` as a subprocess and reads `final_state.json` and the `--json` output itself, so a change to either's shape is a change it sees. The one study kept in this repo is [scripts/evidence_study.py](scripts/evidence_study.py), which reproduces the validation tables of [docs/evidence.md](docs/evidence.md) (`python scripts/evidence_study.py run|nested|report --out DIR`).

## Architecture

### Workflow state machine ([src/aure/workflow/runner.py](src/aure/workflow/runner.py))

A hand-written state machine over `ReflectivityState` (a `TypedDict` in [src/aure/state.py](src/aure/state.py)). `run_workflow_with_checkpoints` iterates `NODE_ORDER` and follows the `ROUTING_FUNCTIONS` to pick the next node:

```
START → intake → analysis → modeling → fitting → evaluation ─┐
                                ▲              │              │
                                │              └─ (bounds) ──┘
                                └─ (refine model) ───────────┘
                                                              │
                                                            COMPLETE / END
```

Each node lives in [src/aure/nodes/](src/aure/nodes/) and returns a state-delta dict:

- `intake` — load probe, LLM-parse the sample description into `ParsedSample` (substrate / layers / ambient / hypothesis); a second LLM call from the `structural-hypothesis-ranking` skill produces a ranked list of candidate structural modifications the refinement loop may try. The user's `-h` hypothesis is folded into that list as top-ranked `origin="user"` entries (and is **not** baked into the baseline structure); skill-enumerated entries are `origin="skill"`. The data file's free-form run title (`# Run title: …`) is **always** extracted deterministically (regex, no LLM) onto each `DatasetInfo.run_title` and checkpointed, but only *interpreted* when `USE_RUN_TITLE` is enabled — then it seeds `origin="header"` entries ranked between `user` and `skill`, never a correction to the parsed baseline, so a wrong title is rejected by the regression guardrail rather than poisoning every iteration. Conflicting titles among one state's files are reported and discarded, not merged.
- `analysis` — deterministic feature extraction (critical edge → an SLD-contrast hint against the incident medium, Kiessig fringe spacing → total thickness, etc.). No LLM. The critical edge feeds the hypothesis prompts (intake computes it early for that); it never sets or corrects a model value.
- `modeling` — LLM generates / refines a `ModelDefinition` JSON. When entered from `evaluation`, the LLM is told whether to do a parameter tweak or realize a specific structural hypothesis. The run's states are attached to every model (`_attach_state_metadata`) — one state or several — because the state builder is the only reader of a state's overrides. A **single** state is then folded (`_fold_single_state`, on the initial build and after every refinement) so the model reads as one description: its declared `layers` / `substrate` replace the description-derived stack verbatim and live on the model only, while its `ambient` / `intensity` / `back_reflection` stay on the state — out of the refine LLM's reach — with the model-level fields rewritten to match. With two or more states a state's `layers` stay on it as its override.
- `fitting` — builds a `bumps` `FitProblem` and runs refl1d's optimizer (`lm` / `de` / `dream`). There is one builder (`build_states_problem`), so one fitter (`run_states_refl1d_fit`) and one web simulator (`_compute_states_simulation`); `run_fit_for_model` is the entry point. `build_problem` / `build_multi_problem` / `build_experiment` and `run_refl1d_fit` / `run_multi_refl1d_fit` are thin views onto them, and a model with no `states` block (an older checkpoint, a hand-built definition) is given the one state it implies by `model_builder.with_states` — never add a second implementation behind one of those names. A single curve reports the flat shape (`per_file_results=None`, unprefixed names). Optional **thin-layer SLD mode enumeration** (env `MODE_ENUMERATION=1`, one state with one file only): before the main fit, re-seed each layer thinner than `THIN_LAYER_MODE_K × 2π/Q_max` across discrete SLDs, cheap-polish each, and start from the best basin (escapes the Δρ·t-ridge local minima a single run can't cross). Off by default, logged, never fatal. Every **DREAM** fit also gets a `posterior` summary (`fitting._attach_posterior` → `tools.posterior_tools.summarize_dream_fit`, [docs/evidence.md](docs/evidence.md)): split-R̂ convergence, where the best point sits in its posterior, Occam factors and BIC's measured error, the bridge-sampling evidence (`EVIDENCE_PROPOSALS` extra likelihood calls; the problem's parameters are restored after), and the `fit_trusted` / `evidence_trusted` verdicts. Measurement only — a failure is logged and the fit kept without it.
- `evaluation` — LLM judges fit quality (χ², BIC, residual structure, parameter sanity) and chooses next route. Has **deterministic regression guardrails**: if χ² or BIC got worse after a refinement, the previous model is restored and the attempted hypothesis is marked rejected. When the latest fit and the evidence baseline (`best_evidence`, trusted fits only) both carry a **trusted** posterior evidence, `fitting` compares them and the evidence decides instead of BIC (`model_comparison` on the fit records which criterion decided and what BIC alone would have said). When BIC reverts a change the *provisional* bridge evidence clearly favours (`contested`), the revert stands but the hypothesis stays `tried` ("inconclusive") rather than `rejected` — provisional evidence may contest a BIC verdict, never decide one. A deterministic **SLD-profile artifact check** (`tools.feature_tools.detect_profile_artifacts`) flags non-physical erf-tail excursions (profile leaving the range its bounding media can produce — a χ²-invisible defect) as an issue with a two-branch remedy suggestion (tie the roughness, or re-label as a profile parametrization) and vetoes acceptance; the σ/thickness ratio is surfaced as an informational concern only.
  It then applies the **deterministic χ² stop** (`_clamp_acceptance_to_chi2`): a finite χ² inside `chi2_min ≤ χ² ≤ chi2_max` forces `acceptable = True`, so the loop stops instead of re-litigating a passing fit. One-directional — only `False → True`, so *above* the ceiling the LLM's verdict still decides and none of the guards below are consulted. It **stands down** (declining to force acceptance; the LLM's verdict decides) on a vetoed profile (`_profile_artifact`), on a profile that was not *verified* (`_profile_checked` unset: no exported profile as in library runs, detector returned `checked=False`, or a co-refinement where any one state reported no profile — every state is checked, each against its own effective media, and partial coverage leaves the whole fit unverified), on a per-file/per-state χ² over the ceiling or carrying the `+inf` fit-failed sentinel, and below `chi2_min` (default 0.5, `0` disables — a reduced χ² far under 1 is evidence about the `dR` column, not about the structure, so it must not read as a pass; the node also records it as an issue and `prompts._format_chi2_floor` tells the evaluator what it implies). `_simple_evaluation` never asserts acceptance, so the clamp is the single acceptance point. **Ordering invariant:** the clamp must run *after* `_detect_profile_artifacts_into`, whose two markers it reads — hoisted above, both are unset, "not checked" means stand down, and the χ² stop silently becomes dead code. `CHI2_MAX` / `CHI2_MIN` (setup keys `chi2_max` / `chi2_min`) are pinned into `state` by the runner on the first pass, so a resume keeps the window it was launched with.
  When the fit isn't acceptable **and** there's a signal worth it (residual fringes, χ² stalled ≥2 iters, or no `pending` hypotheses left), it runs a **gated revision step**: re-selects skills from the observed artifacts (`select_skills(..., extra_context=…)`), proposes new `origin="evaluation"` hypotheses, and re-ranks the list.
- `routing.*` — pure functions returning the edge name; no state mutation.

Routing lives in `nodes/routing.py` (`route_after_*`, pure functions). After the loop breaks, a terminal block in the runner runs `finalize` (select the reported model — profile-vetoed fits set aside, then **lowest χ² with a parsimony tie-break** among fits within `FINAL_SELECTION_TOL` — or, when every candidate in the tier carries a trusted posterior evidence, the highest evidence on a common prior with parsimony inside `EVIDENCE_MARGIN`; plus a second, reporting-only message listing the still-`pending` hypotheses and what was attempted, which `cli` re-renders for the `analyze` report and `aure batch` through the shared `pending_hypotheses` / `hypothesis_label` / `format_attempted_counts` helpers) and the optional `final_fit` (uncertainty polish) — see [docs/finalization.md](docs/finalization.md). Selection **sets profile-vetoed fits aside** first (reading the `profile_artifact` flag `evaluation` stamps on each judged `FitResult`), reporting one only if every fit was vetoed — the excursion buys χ², so ranking on χ² alone would report the model `evaluation` rejected. Sub-floor fits are set aside the same way, one tier above vetoed ones (physically plausible but its χ² describes the `dR` column, versus physically impossible), so the ladder is clean-and-in-window → clean-but-sub-floor → vetoed; `final_fit` skips the polish for either. The veto reaches every surface that renders the answer — the report, `--json`, `aure batch`, both web tabs, `final_fit`'s gate and the ISAAC export's context/warnings — via the `profile_artifact` flag and `final_selection`; a new such surface is expected to disclose it too. Which fit those surfaces *report* is resolved once too, by `state.reported_fit`: the adopted final polish when there is one (its values are in `current_model`, so its χ², method and ± are the ones to show), else `state.selected_fit` — never index `final_selection` at a call site; five copies of that each showed the exploration fit under a model holding the polish's values. The polish's `FitResult` is stamped `final_fit: True` and is not an iteration (`state.exploration_fits`). The same surfaces disclose the **posterior check** of the reported answer, resolved once by `posterior_tools.posterior_for_report` (the final DREAM polish when it ran, else the selected fit); `final_fit` also places the exploration optimum in that posterior, which is how a run learns its loop compared models at a local minimum. `run_prepare` (and the `prepare` command / `aure batch` `prepare` mode) stops after `modeling`, writing a `problem.json` consumable directly by refl1d.

### Models are JSON

Models are stored as `ModelDefinition` dicts (see `state.py`); refl1d `Experiment`/`FitProblem` objects are built from them on-the-fly in [nodes/model_builder.py](src/aure/nodes/model_builder.py). When extending model semantics, change the dict schema + builder together — don't reintroduce script-string round-tripping.

**Held parameters.** Every structural parameter is held the same way — a layer's `sld` / `thickness` / `roughness`, the ambient's `sld`, the substrate's `roughness`: `<key>_fixed: true`, or a window with `<key>_min == <key>_max` (the spelling models wrote before the flag). `model_builder.PINNABLE` / `is_pinned` are the single definition; add a parameter there, not a special case elsewhere. The builder sets a held parameter and does not range it — never hand the optimizer a zero-width range, which is still a free parameter (one more in BIC's k, sitting on both bounds). Everything that widens, counts or reseeds parameters skips them (`_widen_all_bounds_json`, `_expand_model_bounds`, `_count_free_params`, mode enumeration, the initial build's ±2.5 SLD expansion and fringe-derived roughness). `modeling._restore_baseline_pins` re-applies whatever the **baseline** model holds after every refinement, because the refine LLM re-emits the whole model and a user's stated constant must not depend on it being copied; only baseline pins are sticky. **Held wins over tied** (`_tie_across_states`): a tied parameter held in any state is held in all of them, two different held values in one tied group raise `ValueError` (also at model build, via `check_state_ties`), and a `roughness_tie` on a held roughness is ignored with a warning.

### Co-refinement (multi-file and multi-state)

Two distinct co-refinement modes share the same workflow, and the same builder: "multi-state" means "built by the state builder", and one state is simply its one-state case. Nothing chooses a builder, so there is no routing predicate — do not reintroduce a test for whether a lone state "qualifies" for the state builder; that test dropped a single state's nuisance keys, then its `layers`, then its `ambient` / `intensity` / `back_reflection`.

- **Multi-file (single physical sample)**: several data files of *the same physical sample* (e.g. spliced Q-segments) in one state share one refl1d `Sample` so every layer parameter is tied automatically. Driven via `data_files=[…]` / `-d` flag / `data_files:` in a manifest. One state prefixes no parameter name (`intensity <label>`, `THF rho`, `background`), so the problem reads like a flat single-sample one; `apply_parameters` still accepts the `"<state> …"` names older single-state runs stored.
- **Multi-state (different physical states of one sample)**: several physical states — e.g. solvent contrast, anneal step, applied potential — each with their own data file(s) and `ambient`/`intensity`/`back_reflection`. Structural parameters are tied **across states** based on `shared_parameters` (whitelist) or `unshared_parameters` (blacklist); the default tied set is `thickness`, `material.rho`, `interface` per layer plus substrate `interface`. Driven via a `states:` block in the YAML config (`-c config.yaml`) or per-job in a manifest. Built by `build_states_problem` in [model_builder.py](src/aure/nodes/model_builder.py), which aliases shared `bumps.Parameter` objects across the per-state samples (`_tie_across_states`: among **every** state that has the layer, not anchored on the first) and then names the parameters from the objects themselves, over each state's *own effective stack*: one object serving ≥2 states keeps `"<layer> <attr>"`, one serving a single state is `"<state> <layer> <attr>"` — so unprefixed always means shared, including for a layer that lives only in states' own `layers`. Never decide a name from the tie *spec* or from the model-level template; both left state-only layers colliding. The build raises if two fitted parameters share a name. `finalize._apply_fitted_values` is the inverse: a state's own block takes `"<state> …"`, else the shared name.

`state.iter_states(definition)` and `state.flatten_data_files(states)` are the canonical accessors — they synthesize a one-state view from the flat single-file shape, so consumers don't need to branch. Intake refuses ambiguous flat multi-file invocations where files come from different REF_L set_ids and asks the user to migrate to `states:`. The `multi-state-corefinement` Agent Skill auto-activates whenever `len(states) > 1`.

### Importing refl1d fits ([src/aure/refl1d_import.py](src/aure/refl1d_import.py))

`aure import-refl1d REFL1D_DIR -o OUTPUT_DIR` ingests a hand-run refl1d `problem.json` into an AuRE workspace so it can be opened with `aure serve`, evaluated, or extended via `aure resume`. The module:

- `definition_from_problem(problem)` walks `problem.models`, groups experiments by sample identity (`id(sample)`), and reconstructs a `ModelDefinition` with explicit `states`. Tied-parameter detection uses Python identity on `bumps.Parameter` instances (which is the protocol `build_states_problem` follows). Material-name heuristics guess `back_reflection` orientation; `--back-reflection` overrides.
- `extract_fit_result_from_problem(problem, …)` — moved from `cli.py`; used by the importer.
- Probes are dumped to `<output_dir>/data/*.txt` so the imported run is self-contained.

### Checkpoints ([src/aure/workflow/checkpoints.py](src/aure/workflow/checkpoints.py))

State is serialized to JSON after every node into `output_dir/checkpoints/NNN_<node>.json`, plus `run_info.json` and `final_state.json`. `aure resume` reloads from any checkpoint; `aure inspect-checkpoint` dumps one; `aure checkpoints` lists them. When adding state fields, make sure they're JSON-serializable (numpy arrays are handled, but watch for refl1d/bumps objects — those are built on demand from the JSON model, never persisted directly).

### Agent Skills ([src/aure/skills/](src/aure/skills/))

Two directories hold `SKILL.md` files and they are for opposite audiences.
`src/aure/skills/` holds **science** skills, selected at run time and rendered
into LLM prompts. `.claude/skills/` holds **developer** skills — checklists for
someone editing this repo, e.g. `add-data-format` for teaching AuRE a new file
format. A file in the wrong one fails silently in both directions
(`tests/test_developer_skills.py` pins the split). The rest of this section is
about the science skills.

Each skill is a directory containing a `SKILL.md` (Agent Skills spec format). `selector.select_skills(...)` chooses which to inject into LLM prompts based on the parsed sample (e.g. `polymer-films`, `metal-oxide-interfaces`, `solvent-contrast-matching`, `sei-layer-analysis`, `neutron-reflectometry`). The `structural-hypothesis-ranking` skill is special — it drives the initial hypothesis list used by the refinement loop, not the modeling prompt directly. That list is then mutated through a single guarded merge in [nodes/hypotheses.py](src/aure/nodes/hypotheses.py): `modeling` may only change entry *status* (membership-frozen), while `evaluation` may append new entries and re-rank. Skills are loaded via `SkillRegistry` and sent as the system message of each skill-bearing call (`llm/messages.py`); the templates in `nodes/prompts.py` only say so under their `## Domain Knowledge` heading.

### LLM layer ([src/aure/llm/](src/aure/llm/))

- `config.py` — reads env vars, returns a normalized config dict; supports `openai`, `gemini`, `local` (OpenAI-compatible) and `claude_code`.
- `providers/` — one module per backend; `get_llm()` dispatches.
- `messages.py` — `prompt_messages(prompt, skill_context)`: the skill text as a `SystemMessage`, then the request as a `HumanMessage`. Providers cache a prompt's prefix, and the skill text is most of every large prompt, so it goes first and alone, byte-identical for every call with the same skills. A template must never carry the skill text itself.
- `timeout.py` — signal-based wrapper (`invoke_with_timeout`, raises `LLMTimeoutError`); the per-call timeout comes from `LLM_TIMEOUT`.
- `ledger.py` — every call is recorded at that same chokepoint, never at the call sites, so a node added later cannot be forgotten. `llm_calls.jsonl` (always, with `-o`) carries cost and token counts; `llm_trace.jsonl` (opt-in, `AURE_LLM_LOG_TEXT=1`) carries the exchange itself. `seq` joins them and is allocated once under one lock. Measurement only — a recording failure is swallowed rather than allowed to fail an analysis, and `cost_usd`/token counts are `None` when unreported, never `0`.
- Any OpenAI-compatible endpoint (a self-hosted server, or a remote facility inference API) is reached through the `local` provider with `LLM_BASE_URL` + `LLM_API_KEY`. AuRE deliberately carries **no** provider-specific credential code: obtaining and refreshing a facility token is the facility's tooling's job, not AuRE's.
- `providers/claude_code.py` — the one provider that is not an endpoint: it runs `claude -p --output-format json` as a subprocess, with the prompt on stdin (a large `-p @<file>` is never attached, so the model would answer a prompt it never saw). It takes **no credential**, which is the same principle as above rather than an exception to it — the binary already holds whatever auth is in play (subscription, `ANTHROPIC_API_KEY`, Bedrock, Vertex, Foundry), so `llm_available()` checks for the binary instead of a key. It exists because nr-workbench users have Claude Code and often no endpoint, and `nrw aure run` refuses to start without one. It pays ~12k input tokens of Claude Code preamble per call. Because the CLI is conversational and several nodes parse JSON with no tolerance for a preamble (`modeling._cross_state_ties` and `._per_state_structure` parse bare and **swallow the failure**), the shim replaces the system prompt, strips fences, lifts a balanced JSON span out of prose, and retries once — all gated on the prompt having asked for JSON, because the ISAAC exporter asks for a paragraph and uses it verbatim. `raw_content` carries the untouched reply so the call trace records what the model said, not what the shim made of it. `--bare` would shrink the preamble but disables OAuth/keychain auth, which removes the point.

### Web UI

- `aure serve` ([src/aure/web/](src/aure/web/)) — Flask app, dual-mode: interactive setup (no arg) or viewer (`aure serve OUTPUT_DIR`). Three tabs: Setup / History (χ² progression) / Results (R(Q), SLD, live parameter editor with Refl1D-recomputed dashed "User" curve, ISAAC export).

### Setup file format ([src/aure/setup.py](src/aure/setup.py), [aure_config.example.yaml](aure_config.example.yaml))

A "setup" YAML describes ONE analysis run. It is the canonical format shared by:

- `aure analyze -c setup.yaml` (positional DATA_FILE / SAMPLE_DESCRIPTION become optional when the setup carries them)
- `aure batch setup.yaml` — flat single-job manifest (no `jobs:` wrapper required)
- `aure batch manifest.yaml` — each job entry is a setup, merged with the top-level `defaults:` block
- The web UI's Setup tab **Load / Save** buttons (`POST /api/setup/load`, `POST /api/setup/export`)

The schema is **states-only**: every analysis declares its files inside a `states:` block, even a single-file analysis (`states: [{name: state0, data_files: [{file: ...}]}]`). There is no top-level `data_file:` / `data_files:` key. The `aure analyze DATA_FILE` CLI positional remains for ad-hoc one-off runs and internally wraps the file in a synthetic `state0`.

Analyzer-compat synonyms: `describe:` / `description:` for `sample_description:`, and `data:` for `data_files:` inside a state — so output from analyzer's `plan-data` command loads straight into AuRE. A `metadata:` block is preserved verbatim on round-trip but otherwise ignored.

`aure.setup.load_setup` / `dump_setup` / `load_manifest` are the entry points; they reuse `_parse_states` from [config.py](src/aure/config.py) so all multi-state validation lives in one place.

### Optional `export` extra

The ISAAC AI-Ready Data exporter ([src/aure/exporters/isaac.py](src/aure/exporters/isaac.py)) depends on `nr-isaac-format`, fetched from GitHub. Guard imports so the core install (`pip install -e .`) doesn't require it.

## Conventions worth knowing

- All LLM calls go through `invoke_with_timeout(get_llm(), …)` — don't bypass the timeout wrapper, and don't call `langchain_*` clients directly from nodes.
- Workflow nodes mutate state **only** by returning a dict; never call `state.update(...)` in-place. The list fields that accumulate (`messages`, `fit_results`, `model_history`, `llm_calls`) are appended by `runner._merge_state_updates`, so returning `{"messages": [...]}` appends; every other key is overwritten.
- `route_*` functions in `nodes/routing.py` must be pure — the runner calls them to pick the next node and they must not have side effects.
- Pre-commit hooks are authoritative for formatting (ruff + taplo + yamllint). Don't hand-format files differently.
- Docker image (`ghcr.io/neutrons-ai/aure`) installs `[export]` and uses `aure` as ENTRYPOINT — changes to the CLI surface area are user-visible there.
- The version is the git tag (setuptools-scm): a release is pushing `vX.Y.Z`, with nothing to bump. Never add a `version =` literal to `pyproject.toml` (`tests/test_version.py` pins its absence). A build without git history needs `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_AURE`, which is how the Dockerfile gets its version (`AURE_VERSION` build arg, computed in CI); an editable install keeps the version it was installed with, so reinstall after pulling a new tag.
