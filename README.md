# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`.

`main.py` (Python 3.13 stdlib only, no network, deterministic) reads one JSON
line per `.in` file from `MAKEFUN_INPUT_DIR` (default `/input`) and writes one
JSON line per matching `.out` file to `MAKEFUN_OUTPUT_DIR` (default
`/output`). It classifies a vibration-amplitude series as `sustained_rise`,
`step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, and
estimates the change onset time when there is one.

Method, in brief: work in log10 space; separate inactive floor readings by
the largest gap in sorted log-values; drop isolated sensor glitches;
smooth with a rolling median over ±7-day windows; scan for upward
changepoints with anchor-persistence and raw-reading verification (so
recurring operating levels and restart transients do not count as steps);
walk back from the split to the first sustained departure for the onset;
distinguish a spike (peak then recovery) from a step (plateau holds) from a
sustained rise (level still climbing at the end); for slow rises, extrapolate
the fitted post-onset trend back to the old level. Rules A/B/C for
`insufficient_data` are applied as specified in `RULES.txt`.

Development examples score 8/8 with the kit's reference checker; a 28-case
synthetic stress suite (all labels plus floor blocks, gaps, glitches,
restart transients, recurring levels, cycles, correlated noise) passes 27/28
across the base seed and ~92% across six seeds.
