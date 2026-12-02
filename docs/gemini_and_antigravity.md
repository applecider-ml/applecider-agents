# Running AppleCiDEr Agents with Gemini API & Antigravity

This guide explains how collaborators can run `applecider-agents` (and its 21 multi-messenger, anomaly, GRB, and kilonova tools) either **reproducibly via the Gemini API** (recommended for benchmarks, papers, and batch triage) or **interactively inside Antigravity via MCP**.

> **Design rule:** Deterministic tools compute every astrophysical number (`FLARE`, `flare.rare`, `ASTRANet`, `skymap_3d`, `grb_filter`, `kn_vetoes`, `wide_host`, `archival_veto`, `cross_modal`, `evidence_falsifier`). The language model orchestrates tools, reads unstructured GCN circulars, and writes cited summaries—it never invents measurements.

---

## 1. Reproducible Runs via the Gemini API (Recommended for Benchmarks & Batch Triage)

`applecider-agents` ships with an OpenAI-compatible provider (`applecider_agents/core/provider.py`) that works out of the box with the Gemini API endpoint, as well as local vLLM / Jetstream2 endpoints.

### Setup

1. Install the package with the required extras:
   ```bash
   pip install "applecider-agents[flare,mcp]"
   ```
2. Obtain a Gemini API key and export the provider environment variables:
   ```bash
   export GEMINI_API_KEY="your-gemini-api-key"

   export APPLECIDER_AGENTS_PROVIDER=openai
   export APPLECIDER_AGENTS_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai"
   export APPLECIDER_AGENTS_API_KEY="$GEMINI_API_KEY"
   export APPLECIDER_AGENTS_MODEL="gemini-4-neon"       # or gemini-4-hydrogen / gemini-4-carbon
   export APPLECIDER_AGENTS_EFFORT="medium"             # low | medium | high (controls Gemini 4 thinking budget)
   export FLARE_MODE="dry-run"                          # default: never posts to SkyPortal
   ```

   **Recommended Gemini 4 models & token note:**
   - `gemini-4-neon` — frontier-level reasoning with fast end-to-end completion (recommended for frontier paper benchmarks).
   - `gemini-4-hydrogen` — fast, cost-efficient default for high-throughput triage and GCN extraction.
   - `gemini-4-carbon` — strongest frontier reasoning for complex multi-modal synthesis.
   - Note: On Gemini 4 models, `max_tokens` covers *both* thinking and output tokens; `provider.py` automatically sets `max_tokens=16384`, passes `reasoning_effort`, and preserves multi-turn `thought_signature` (`extra_content`) fields.

### Run Triage, Evaluation, and Multi-Messenger Commands

```bash
# Single-object triage with Gemini 4 driving deterministic tools
applecider-agents triage ZTF22aazcdan --llm

# Blind out-of-taxonomy evaluation (catalogue/TNS tools withheld)
applecider-agents eval --model flare --list ood --llm

# Deterministic multi-messenger CLI tools (zero LLM cost)
applecider-agents multimessenger gcn-gw gw_packet.json
applecider-agents multimessenger gcn-grb grb_packet.json
applecider-agents multimessenger grb-filter grb_candidates.json --min-drb 0.5
applecider-agents multimessenger kn-eval boom_record.json --trigger-mjd 60700.0
applecider-agents multimessenger skymap-3d skymap.multiorder.fits --ra 235.98 --dec 15.22 --host-z 0.227
applecider-agents multimessenger wide-host --ra 187.77 --dec 12.39 --peak-mag 15.8 --catalog-50mgc 50MGC_catalog.fits
applecider-agents multimessenger archival-veto boom_record.json --trigger-mjd 60700.0
```

### Direct Python Usage with the Current `google-genai` SDK (>= 3.5.0)

If you want to call Gemini directly from a custom notebook or pipeline script alongside `applecider_agents.multimessenger`:

```bash
pip install -U google-genai
```

```python
from google import genai
from applecider_agents.multimessenger import parse_gw_circulars, evaluate_3d_skymap_consistency

# 1. Run deterministic tools first
skymap_check = evaluate_3d_skymap_consistency("S230529ay_bayestar.multiorder.fits", 235.98375, 15.22481, host_z=0.227)

# 2. Ask Gemini 4 to synthesize strictly from tool outputs (store=False for stateless reproducibility)
client = genai.Client()
interaction = client.interactions.create(
    model="gemini-4-hydrogen",
    input=f"Summarize the GW counterpart status strictly from this tool output:\n{skymap_check}",
    store=False,
)
print(interaction.output_text)
```

*(For shell-only Gemini workflows without Python, you can also install the `gemini-api` CLI and authenticate with `GEMINI_API_KEY` or `gemini-api configure --no-keyring` on headless Linux.)*

---

## 2. Interactive Use in Antigravity via MCP (21 Tools, No Custom Code)

You can expose all 21 AppleCiDEr tools directly inside **Google Antigravity** (or any MCP-compatible client such as SkyPortal's assistant) via the built-in MCP server.

### Option A — Local Stdio MCP Server

Add the following entry to `~/.gemini/config/mcp_config.json`:

```json
{
  "mcpServers": {
    "applecider": {
      "command": "applecider-agents",
      "args": ["mcp", "--transport", "stdio", "--models", "flare"],
      "env": {
        "FLARE_MODE": "dry-run"
      }
    }
  }
}
```

*(If `applecider-agents` is inside a conda/virtual environment, replace `"command"` with the full path to that environment's `python` and set `"args": ["-m", "applecider_agents.cli", "mcp", "--transport", "stdio", "--models", "flare"]`.)*

### Option B — Shared Remote Streamable HTTP MCP Server (For Group / SkyPortal Use)

Run the server once on a shared host:

```bash
applecider-agents mcp --transport streamable-http --host 127.0.0.1 --port 8765 --models flare,astranet
```

Then collaborators connect from `~/.gemini/config/mcp_config.json`:

```json
{
  "mcpServers": {
    "applecider": {
      "url": "http://127.0.0.1:8765/mcp"
    }
  }
}
```

Verify active tools in Antigravity under **Additional Options (...) > MCP Servers**.

### Tools Exposed over MCP (21 Total)

- **Core & Photometry/Spectra:** `get_photometry`, `get_context`, `light_curve_history`, `catalog_lookup`, `tns_lookup`, `flare_classify`, `flare_anomaly`, `flare_triage`, `flare_analyze_photometry`, `joint_triage`, `skyportal_joint_triage`
- **Multi-Messenger & Evidence-Gated Verification:**
  - `flare_rare_score` (BOOM + NED supervised rare-class scorer)
  - `grb_filter_candidates` (first-alert `drb >= 0.5` + multi-detection ranking + localization/IPN annulus check)
  - `kn_evaluate_candidate` (BOOM deterministic vetoes + forced-photometry fade diagnostics)
  - `gcn_track_gw_event` (GW event status, alias merging, verbatim-grounded candidate eliminations)
  - `gcn_extract_grb_constraints` ($T_{90}$, IPN annuli, afterglow-gated X-ray $\beta_{OX}$ optical range, optical detections/limits, redshift)
  - `skymap_3d_check` (exact Singer+2016 3D conditional distance consistency $P(D_L \mid \alpha, \delta)$)
  - `resolve_wide_host_tool` (wide-field $d_{\rm DLR}$ + 50MGC/NED host resolution with Local Group guard)
  - `archival_veto_check` (pre-trigger / recurring CV outbursts, faint red M-dwarf locus, WISE AGN vs dusty ILRT hints)
  - `cross_modal_contradiction_check` (FLARE vs ASTRANet / $M_{\rm peak}$ / fade-rate contradictions + dual KN/afterglow routing)
  - `evidence_falsifier` (evidence-gated falsifier and channel-specific follow-up recommender)

---

## 3. Interoperability with `skyportal/Circex` (`nasa-gcn/gcn-schema`)

[`skyportal/Circex`](https://github.com/skyportal/Circex) and `applecider-agents` are complementary layers in the SkyPortal multi-messenger stack:
- **`Circex`** parses individual optical GCN circulars into `nasa-gcn/gcn-schema` JSON records (`photometry` magnitudes/limits, filters, observation epochs).
- **`applecider-agents`** performs **cross-circular episode synthesis** and **multi-messenger physical triage**: GW retraction/downgrade tracking, cross-survey alias resolution (`AT` / `SN` / `ZTF` / `GOTO` / `WINTER`), spectroscopic/pre-merger candidate eliminations with verbatim evidence guards (`gcn_track_gw_event`), high-energy $T_{90}$, IPN annuli, and X-ray $\beta_{\mathrm{OX}}$ predictions (`gcn_extract_grb_constraints`), 3D skymap checks, and alert-stream fusion.

Pass the `CircularExtraction` records that Circex returns (`extraction.model_dump(mode="json")`) to `parse_grb_circulars(..., circex_records=...)` or to the MCP tool `gcn_extract_grb_constraints`:

```python
from applecider_agents.multimessenger import parse_grb_circulars

constraints = parse_grb_circulars(
    "GRB 190106A",
    raw_circulars,                    # archive records: circularId, subject, body
    circex_records=circex_records,    # one CircularExtraction dict per circular
)
```

The adapter (`ingest_circex_records`) reads `localization` (`ra`, `dec`, `ra_dec_error` in degrees), `photometry` rows (`mag` or `limiting_mag` as optical reports, `energy_flux` up to 12 keV as X-ray constraints with the $\beta_{\mathrm{OX}}$ optical range), `redshift.redshift` and `event.event_name`. Each merged item carries `source: "circex"`, the Circex provenance snippet as `quote`, and `grounded`: `True` when the snippet is found verbatim in the circular with the same id, `None` when that circular was not supplied. An item whose snippet is absent from its circular is dropped, and a record that Circex flags as a retraction is skipped; both are counted in `circex_stats`. The first redshift in record order is kept, so a caller who needs the latest value should pass the records newest first.

Inside Antigravity or SkyPortal, `circex serve` and `applecider-agents mcp` can also run side by side as separate MCP servers without conflict.

---

## 4. Privacy & Publishing Safety Notes

- `FLARE_MODE` defaults to **`dry-run`** — nothing is posted to SkyPortal/Fritz unless explicitly set to `FLARE_MODE=comment` and `--post` is passed.
- When sending anonymized benchmark cards or GCN circulars to any external API, never include private Fritz tokens, unpublished partnership alert payloads, or un-anonymized proprietary metadata.
- For blind paper benchmarks, always set `temperature=0`, record prompt and packet SHA256 hashes, and run the shared verbatim evidence guard (`verify_gw_dossier` / `verify_grb_constraints`).
