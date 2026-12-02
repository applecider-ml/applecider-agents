# Candidate reassessment pilot

Apply these files at the repository root of applecider-ml/applecider-agents, base 1c2683f94091f6064362d25320f4bcf85e2447cd. Install the project in your Python environment. For baseline preparation use skyportal/Circex at commit 81283a9 with its dependencies installed. Run from the repository root.

```sh
R=experiments/circular_replay
python "$R/pilot.py" prepare grb-a 35314 35316 35317 35318 35319 35322 35323 35333
python "$R/pilot.py" prepare grb-b 35334 35335 35339 35341 35342
for burst in grb-a grb-b; do
  python "$R/circex_input.py" "$burst/archive.json" "$burst/cx.json"
  python "$R/jetstream.py" "$burst/archive.json" "$burst/model-run" --circex "$burst/cx.json"
done
```

Supply JETSTREAM_API_KEY through your environment for the final command. Each response receives only the circulars released so far plus its own prior valid decisions. The deterministic comparator receives the same circular prefix and its Circex regex records. Inspect failed steps separately. An exact quote establishes textual provenance; independent assessment of the decision is still required. The selected sequences use current archived bodies sorted by submission time. They are exploratory subsets; public event names may be familiar to a model. Compare the usefulness of recalculated decisions by independent review before making claims about telescope time or accuracy. Unsupported parser flags have no performance estimate.

The accompanying redshift regression runs with `python -m pytest -q tests/test_circex_real_extractions.py`.
