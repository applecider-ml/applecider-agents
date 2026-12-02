# Open-Model Light-Curve Evaluation & LUSTRE Pitfall-Verified Triage

`applecider_agents.lustre` extends `applecider-agents` with direct open-weight language model light-curve evaluation, deterministic physical response validation, and stratum-calibrated conformal/disguise triage (`--model lustre`).

## 1. Workflow: Ask Open Models What They Think, Then Validate Physically

When evaluating open-weight models (`Qwen2.5`, `Qwen3`, `Llama-3.2`, etc. served via `vLLM`, `Ollama`, `llama.cpp`, or `SGLang`) directly on multi-band light curves:

1. **Leak-Free Causal Serialization (`serialize_blind_lightcurve`)**:
   - Truncates detections strictly to `[0, horizon_days]`.
   - Rebuilds `g - r` and `r - i` paired colors from the observed prefix (`recompute_prefix_colors`) so post-cutoff detections never leak into early epochs.
   - Verifies zero identity, coordinate, or calendar MJD leakage via `applecider_agents.core.blind.leak_scan`.

2. **Deterministic 4-Axis Physics Response Validator (`PhysicsResponseValidator`)**:
   - **Measurement Fidelity**: Requires positive quantitative grounding (observed detection count, span, bands, SNR) and rejects hallucinated filters or span mismatches.
   - **Morphological Consistency**: Verifies claimed color continuum and rise/decline timescales against measured prefix statistics.
   - **Pitfall Immunity**: Flags domain traps documented on ZTF-BTS—specifically `M_pseudo < -21` host photo-$z$ outliers committed as `SLSN` without slow (`>= 18 d`) + blue (`g - r <= 0.05`) light-curve corroboration, off-nuclear or WISE-AGN `TDE` confusions, and low-$|b|$ Galactic-plane stellar outbursts (`CV`) misread as extragalactic supernovae.
   - **Missingness Invariance**: Rejects rationales that infer astrophysical classes from missing host redshift or missing catalog rows, and measures predictive Jensen-Shannon divergence under context masking.

3. **Validator-in-the-Loop Self-Correction (`ask_and_validate_open_model`)**:
   ```python
   from applecider_agents.lustre import ask_and_validate_open_model

   result = ask_and_validate_open_model(
       events,
       context=ctx,
       horizon_days=20.0,
       base_url="http://localhost:8000/v1",
       model="Qwen/Qwen2.5-3B-Instruct",
   )
   print(result["predicted_class"], result["validation"])
   ```

4. **Standardized Max-Mondrian Conformal & Disguise Triage (`StandardizedMaxMondrianCalibrator`, `ShrinkageDisguiseDetector`)**:
   - Guarantees simultaneous finite-sample coverage across `(horizon, missingness)` strata and rare transient classes (`TDE`, `SLSN`) without cell shattering.
   - Combines normalized latent Mahalanobis distance with coarse progenitor free-energy conflict to flag disguised out-of-taxonomy transients.

## 2. CLI & MCP Usage

```bash
# Deterministic pitfall-verified triage
applecider-agents triage --model lustre ZTF21aagmqic --horizon 20

# OpenAI-compatible open-weight model loop (vLLM / Ollama)
APPLECIDER_AGENTS_PROVIDER=openai \
APPLECIDER_AGENTS_BASE_URL=http://localhost:8000/v1 \
APPLECIDER_AGENTS_MODEL=Qwen/Qwen2.5-3B-Instruct \
applecider-agents triage --model lustre ZTF21aagmqic --llm

# Expose LUSTRE tools alongside FLARE over MCP
applecider-agents mcp --models flare,lustre
```

## 3. ZTF-BTS Open-Model Validation Benchmark (`1,575` Test + `53` Out-of-Taxonomy Transients)

Evaluated on the frozen causal `ZTF-BTS` 6-class split (`SN Ia`, `SN CC`, `SLSN`, `TDE`, `AGN`, `CV`; $h = 100$ d, zero subsampling) plus `53` out-of-taxonomy events:

| Method / Open-Weight Backbone | Macro-$F_1$ | Worst-Stratum Cov. (`WSCC@90%`) | Mean Set Size | OOD `AUROC` | `PVPR-Strict` |
|---|---:|---:|---:|---:|---:|
| `Qwen2.5-3B-Instruct` (Zero-Shot Raw LC) | `0.0828` | `0.6872` | `2.17` | `0.3666` | `0.0305` |
| `Qwen2.5-VL-7B-Instruct` (Rendered Multi-Band Plot) | `0.1437` | `0.7275` | `1.54` | `0.6807` | `0.0343` |
| `AppleCiDEr` Agent Loop (`Llama-3.2-3B` + `FLARE`) | `0.1836` | `0.7209` | `2.30` | `0.3162` | `0.0190` |
| `Time-LLM` (`Qwen2.5-1.5B` Patch Reprogramming) | `0.5418` | `0.8689` | `1.22` | `0.6150` | — |
| `Vanilla Text-QLoRA SFT` (`Qwen2.5-1.5B`) | `0.5388` | `0.8775` | `1.35` | `0.5749` | `0.0000` |
| `FLARE` (Causal LightGBM Baseline) | `0.8204` | `0.8955` | `1.29` | `0.8039` | — |
| **`LUSTRE` (`Qwen2.5-1.5B`, 3-seed / `m_seq=12`)** | **`0.8180` / `0.8382`** | **`0.9267` / `0.9306`** | **`1.41` / `1.30`** | **`0.8486` / `0.8676`** | **`0.9532`** |
| **`LUSTRE` (`Qwen3-4B`)** | **`0.8427`** | **`0.9049`** | **`1.35`** | **`0.8340`** | **`0.9448`** |
| **`LUSTRE` (`Qwen2.5-7B`)** | **`0.8496`** | **`0.9229`** | **`1.35`** | **`0.8556`** | **`0.9479`** |

