# Agents for AppleCiDEr

Triage agents for the [AppleCiDEr](https://github.com/applecider-ml) transient models. The first module wraps
[FLARE](https://github.com/applecider-ml/flare) (photometric classification, conformal sets, blind consensus anomaly alarm);
ASTRANet (spectra) is the second folder.

Agents are kept separate from the model packages on purpose. A model repo stays a dependency-light,
citable classifier. This repo holds what sits between a model and a human: the deterministic tools that
fetch and compute, the typed report, the rules for reading the numbers, the LLM loop that composes a
verdict, one MCP server that exposes all of it to SkyPortal's assistant, and the gate that decides what
gets posted where. **Every number in a report comes from a tool call; the language model never does science.**

```
applecider_agents/
  core/           report.py (typed Report), object_tools.py (photometry, context, full history, BTS, TNS),
                  loop.py (Claude tool-use loop), mcp.py (one server, all models), skyportal_client.py, eval.py, registry.py
  collaboration/  Multi-agent investigation, evidence-gated falsifier (falsifier.py), and specialist reconciliation
  multimessenger/ GCN GW/GRB circular readers, closed-enum ProvenanceGuard, multi-pipeline campaign runner,
                  Swift-XRT astrometric matching, GRB DRB filter, KN forced-photometry vetoes, 3D LVK skymap check
  zero_label/     AST-sandboxed phenomenological scoring functions, empirical percentile-rank ML+agent fusion,
                  causal exposure-level intra-night features, and known-pool contamination auditor
  boom_connector/ Adapter and scanner for the BOOM alert broker (ZTF alert collections,
                  pre-staged crossmatches, discovery leaderboards, and UI card export)
  flare/          tools.py (flare_classify, flare_anomaly, flare_analyze_photometry), triage.py (reading guide + rule verdict)
  astranet/       tools.py (get_spectra, astranet_classify, astranet_novelty), triage.py (reading guide + rule verdict)
```

![AppleCiDEr Agents Architecture](docs/architecture_v2.svg)

## Install and run

```bash
pip install "applecider-agents[flare,mcp]"      # flare-transients[skyportal] + the MCP SDK
applecider-agents triage ZTF22aazcdan            # rule-based verdict, no LLM, works anywhere
applecider-agents triage ZTF22aazcdan --llm      # Claude loop over the same tools (ANTHROPIC_API_KEY)
applecider-agents collaborate ZTF22aazcdan --detailed # Multi-agent specialist debate & discovery report
applecider-agents boom-connector scan --limit 50     # Scan broker candidate stream & rank discoveries
applecider-agents boom-connector triage ZTF25abhoijc --detailed # Triage broker alert with multi-agent team
applecider-agents mcp --transport streamable-http --port 8765 --models flare
applecider-agents eval --model flare --list ood  # the benchmark's out-of-taxonomy hold-out, run blind (no catalogue tools)
```

For an interactive visual overview of the multi-agent architecture, open [docs/index.html](docs/index.html) (or deploy via GitHub Pages). For step-by-step collaborator instructions on running with the **Gemini 4 API** or connecting all 21 MCP tools to **Antigravity**, see [docs/gemini_and_antigravity.md](docs/gemini_and_antigravity.md).

The benchmark tables (catalogue and context blocks) are read from the public flare repository and cached
locally on first use; light curves come from local event files when `APPLECIDER_EVENTS_DIRS` is set and
otherwise from the broker archive through `flare.fetch` (BOOM when configured). No path is machine-specific,
so the same commands run in a container or next to SkyPortal.

## Joint FLARE + ASTRANet and SkyPortal connector

```bash
applecider-agents skyportal triage SOURCE_ID --model joint --detailed
applecider-agents skyportal scan --since-days 1 --limit 20
applecider-agents collaborate SOURCE_ID --model joint --detailed
```

See [setup, input requirements, publishing, and validation](docs/joint_workflow.md).
The joint report keeps the two models' measurements separate, records missing data,
and flags class disagreements. Follow-up scores are heuristic rankings, not
probabilities of scientific discovery. `--llm` adds an advisory synthesis without
changing model measurements or rule decisions. SkyPortal reads are enabled by
credentials; publishing requires explicit `--post` and `FLARE_MODE=comment`.

## What the agent does in SkyPortal

FLARE already runs as an analysis service (OSG plugin) and writes a classification and an annotation set
on the source page. The agent adds the layer above the numbers:

1. **Reads the whole object, not one score.** Classifier probabilities and the 90% set from the model
   matched to the light curve's phase (day 5, 10, 20 or full curve), credibility, the blind consensus
   anomaly alarm at 1%, 5% and 10% false-alarm rates, host offset and photo-z, Gaia
   astrometry, WISE colour, the years-long activity span of the full photometric history, the BTS and TNS records. One call,
   one verdict: ordinary / needs_spectrum / anomaly_review / likely_stellar_or_agn /
   already_classified / insufficient_data, with a priority 0-3 and one fact per tool as evidence.
2. **Knows the pitfalls the paper measured.** "SLSN in the set" is a true SLSN 21% of the time,
   "argmax SLSN" 64%, a photo-z luminosity below -21 mag alone 1%; a nuclear object active for three
   years is an AGN, not a transient; the anomaly alarm of an early light curve is calibrated against known
   objects with a similar number of detections, and the 1% alarm counts only from 8 detections. The
   reading guide travels with every `flare_triage` result, so SkyPortal's own assistant applies it.
3. **Answers questions, not just alerts.** Through MCP the assistant can be asked "why did FLARE call
   this SN CC?", "is this worth a spectrum tonight?", "which of tonight's twelve candidates are most likely
   to be superluminous?", and answer with tool results it can cite.
4. **Posts only through a gate.** Comments and annotations go out only under `FLARE_MODE=comment`, to
   named groups, with a daily cap; follow-up requests are never opened by the model.

## ASTRANet agent

`applecider_agents/astranet/` adds the spectroscopic module. It calls `astranet.skyportal.analyze`,
the function the SkyPortal analysis service runs, once per object on every spectrum of the source.

| tool | what it returns |
|---|---|
| `get_spectra` | the spectra of the source (instrument, date, wavelength range) and the source redshift |
| `astranet_classify` | object probabilities over Ia, Ibc, SLSN, II, AGN, CV, TDE, spectra agreeing, per-spectrum class and member agreement; `use_redshift=false` withholds the redshift |
| `astranet_novelty` | object-level novelty p-value in its redshift stratum and alarms at 1, 5, 10 and 15 % |
| `astranet_triage` (MCP) | rule-based verdict, evidence per tool and the reading guide |
| `astranet_analyze_spectrum` (MCP) | the service result for one spectrum the caller already holds |

```bash
pip install "applecider-agents[astranet,mcp]"
export ASTRANET_MODELS=/path/to/models          # twelve checkpoints + novelty.joblib (astranet tools/fetch_weights.py)
export SKYPORTAL_URL=... SKYPORTAL_TOKEN=...    # spectra are read from SkyPortal; or APPLECIDER_SPECTRA_DIRS=/dir/with/<obj_id>*.dat
applecider-agents triage --model astranet ZTF22abftjko
applecider-agents mcp --models flare,astranet
```

Verdicts for a spectroscopic model: `anomaly_review` on a novelty alarm at 1 % (or at 5 % for a
common class), `needs_spectrum` when the spectra disagree, the top probability is below 0.6, or the
class is SLSN or TDE without a redshift (it then asks for a redshift or a second spectrum),
`likely_stellar_or_agn` for a confident AGN or CV, `ordinary` otherwise. The report reuses the
shared `Report`: `flare_label` holds the ASTRANet class, `prediction_set` the classes predicted by
at least one spectrum, `credibility` the novelty p-value, and the comment carries the `[ASTRANet]`
prefix.

## Multi-messenger tools

`applecider_agents.multimessenger` holds deterministic tools for gravitational-wave and gamma-ray-burst follow-up. They run without a language model and are exposed three ways: Python functions, `applecider-agents multimessenger <command>`, and the MCP server.

| Tool | What it returns |
| --- | --- |
| `gcn_track_gw_event` | Status of a GW event, candidate aliases merged across circulars, and candidates ruled out by a circular, each with a verbatim quote |
| `gcn_extract_grb_constraints` | T90, IPN annuli, X-ray flux with the implied optical range, optical detections and limits, redshift, and every quoted sky position with its error radius |
| `grb_filter_candidates` | Sky-map candidates cut on first-alert `drb`, pre-trigger detections and an optional localization, ranked with multi-detection sources first |
| `kn_evaluate_candidate` | Vetoes from a BOOM record (star, moving object, Gaia astrometry, VSX variable, Milliquas AGN, pre-trigger detection) and the forced-photometry fade rate |
| `skymap_3d_check` | 2D credible level and consistency of a host distance with the conditional distance posterior of an LVK sky map |
| `resolve_wide_host_tool` | Best host from the NED cross-match (and an optional 50 Mpc catalogue) by d_DLR and projected offset, with the physical regime |
| `archival_veto_check` | Pre-trigger and recurring activity, red stellar counterparts, mid-infrared colour |
| `cross_modal_contradiction_check` | Disagreements between photometric class, spectral class, luminosity and fade rate |
| `flare_rare_score` | Rare-class score from FLARE, when the installed FLARE ships `flare.rare` |

`apply_evidence_gated_falsifier` combines these outputs: a candidate is downgraded only by a cited fact (a veto above or a grounded circular), and a physical contradiction or a rare host regime raises its priority.

## Zero-label discovery and multi-pipeline campaign tracking

`applecider_agents.zero_label` implements AST-sandboxed phenomenological scoring, equal-weight empirical percentile-rank fusion `C = (rank(T_LFO) + rank(A)) / 2`, strictly causal exposure-level intra-night features, and known-pool background auditing (zero rare labels inspected). `applecider_agents.multimessenger.campaign` pairs causal optical/XRT snapshots with chronological circular batches under a closed-enum verbatim `ProvenanceGuard` (`>= 10` characters) and deterministic optical pre-trigger overrides:

```bash
applecider-agents zero-label intranight detections.json --t-cut 60002.0
applecider-agents zero-label score rule.py features.json --ml-scores ml_scores.json
applecider-agents multimessenger track-campaign episode.json                      # deterministic optical/XRT only
applecider-agents multimessenger track-campaign episode.json --llm --guard-repair # + provenance-guarded LLM & 1-turn repair
```

`applecider_agents.multimessenger.supervisor` adds bounded single-turn guard-feedback repair (`--guard-repair`), zero-token deterministic specialist consensus (`combine_specialist_snapshots`), and selective conflict arbitration (`SelectiveConflictArbiter`) firing only on direct confirm-vs-veto clashes under the same verbatim `ProvenanceGuard`.

Three points to keep in mind when reading the outputs. The circular parsers verify that a quote exists in the circular, and a rule-out additionally requires the cue in the candidate's own sentence without a negation; they stay conservative, so a candidate left `viable` may still have been discussed. The list of sky positions is uninterpreted: a position can be superseded or belong to a host or an unrelated source, and a localization quoted at 68% should be passed with `"containment": 0.68` so the filter widens it before cutting. The sky-map check needs `pip install "applecider-agents[multimessenger]"`.

## Modes and cost

`FLARE_MODE=dry-run` (default) never posts. The rule-based verdict costs nothing; the LLM loop is 6-9 tool
calls per object with `claude-opus-5` (a few cents). Every run appends tool calls, token usage and the
report to `APPLECIDER_AGENTS_LOG/reports.jsonl`.

## Adding a model

A folder with `tools.py` (the model's `@beta_tool` functions), `triage.py` (a reading guide and a
rule-based verdict returning `core.report.Report`), and an `__init__.py` that builds and registers a
`core.registry.ModelAgent`. The object tools, the LLM loop, the MCP server, the eval harness and the
SkyPortal gate are shared.
