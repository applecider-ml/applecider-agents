# Candidate reassessment pilot

These scripts replay a public GCN circular sequence one circular at a time, for a model and for the deterministic parser. Install the project in your Python environment. For baseline preparation use skyportal/Circex at commit 81283a9 with its dependencies installed. Run from the repository root.

```sh
R=experiments/circular_replay
python "$R/pilot.py" prepare grb-a 35314 35316 35317 35318 35319 35322 35323 35333
python "$R/pilot.py" prepare grb-b 35334 35335 35339 35341 35342
for burst in grb-a grb-b; do
  python "$R/circex_input.py" "$burst/archive.json" "$burst/cx.json"
  python "$R/jetstream.py" "$burst/archive.json" "$burst/model-run" --circex "$burst/cx.json"
done
```

Supply JETSTREAM_API_KEY through your environment for the final command. Each response receives only the circulars released so far plus its own prior valid decisions. The deterministic comparator receives the same circular prefix and its Circex regex records. Inspect failed steps separately. When a sequence exceeds the history limit of `jetstream.py`, the oldest circulars are shortened to their subject line, and the earlier decisions of the model stay complete. An exact quote establishes textual provenance; independent assessment of the decision is still required. The selected sequences use current archived bodies sorted by submission time. They are exploratory subsets; public event names may be familiar to a model. Compare the usefulness of recalculated decisions by independent review before making claims about telescope time or accuracy. Unsupported parser flags have no performance estimate.

The accompanying redshift regression runs with `python -m pytest -q tests/test_circex_real_extractions.py`.
