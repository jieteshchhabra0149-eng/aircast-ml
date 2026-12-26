# AirCast ML

**AI-assisted engineering portfolio experiment** · Multi-site PM₂.₅ forecasting · Python / PyTorch / scikit-learn

A reproducible benchmark that asks: how accurately can historical sensor and weather readings forecast fine particulate matter 6 and 24 hours ahead across Beijing's 12 monitoring stations? This is a standalone learning project, not published research, an operational health warning system, or evidence of independent student authorship.

## Architecture

```
UCI hourly readings → causal missing-value handling + history windows
                                         │
      persistence / 24h seasonal ──────────┤
      ridge / histogram gradient boosting ┤
      causal Conv1D + GRU + attention ─────┤
      patch Transformer ──────────────────┘
                 ↓ validation-only model selection
          independent calibration set → empirical intervals
                 ↓ untouched chronological test period
```

The neural architectures use direct two-horizon heads: the GRU learns local and sequential interactions with attention/gated fusion; the patch Transformer groups four-hour blocks, encodes chronology and learns longer-range interactions. All comparisons use the same origins and history. The classic models use fixed lag and rolling-summary features from the same windows. Models that underperform a simple baseline are reported, not hidden.

## Recorded benchmark results

**420,768 hourly records · 12 stations · 48h history · 39,236 training examples · 8,275 held-out test examples**

![Recorded model comparison](results/model_comparison.png)

Test errors in µg/m³ (lower is better). Actual CPU run, seed 42, 6 neural epochs; not predicted or illustrative scores.

| Model | 6h MAE | 6h RMSE | 24h MAE | 24h RMSE |
|---|---:|---:|---:|---:|
| Last observation (persistence) | 38.56 | 65.95 | 72.85 | 107.05 |
| 24h seasonal persistence | 72.34 | 106.53 | 72.85 | 107.05 |
| Ridge regression | 51.41 | 123.42 | 85.74 | 285.10 |
| Histogram gradient boosting | 38.90 | 66.29 | 65.29 | 100.54 |
| Causal Conv1D + GRU attention | 40.23 | 71.36 | 67.14 | 103.43 |
| Patch Transformer | 37.95 | 65.19 | 66.15 | 98.98 |
| Validation-selected learned models | 38.90 | 66.29 | 66.15 | 98.98 |

### Interpretation

- The patch Transformer had the lowest *retrospective* 6-hour test MAE (37.95), just 1.58% below persistence. Histogram boosting had the lowest 24-hour test MAE (65.29 vs 72.85; 10.37% below persistence). These are test-set observations, not selection decisions.
- Validation-selected learned models were boosting for 6h and the patch Transformer for 24h. Their errors were 38.90 and 66.15. The 6h learned choice did **not** beat persistence, and the strongest retrospective test result should not be treated as a preselected production model.
- Some 24h R² values are negative and ridge extrapolates poorly; these failures are reported rather than removed.
- Nominal 90% calibration intervals covered 78.84% and 74.25% of held-out targets for the selected models. They are **under-calibrated**, not reliable operational warning bounds.

![Recorded forecast and uncertainty](results/forecast_example.png)

The GRU and Transformer contain 23,811 and 28,866 trainable parameters respectively. All 13 local tests passed. The complete numbers and training settings are in [report.json](results/report.json), [metrics.csv](results/metrics.csv), [station_metrics.csv](results/station_metrics.csv), [test results](results/test_results.txt), and [learning curves](results/learning_curves.png). Model weights are not bundled; reproduce them by running the benchmark.

## Reproduce

Use Python 3.12. CPU runs are supported; the original data archive is auto-downloaded and hash checked.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m aircast.benchmark --out runs/benchmark --epochs 6 --stride 6 --threads 2
```

The result folder contains metrics, station-level diagnostics, validation curves, split counts, environment versions, and a prediction example. The recorded results in `results/` are separate from reruns. All three run commands require a fresh output path (a directory for the benchmark, a JSON file for each audit), reject existing files/directories/symlinks before loading the archive, and never overwrite prior results. For repeated experiments, use a different `--out` path; a failed benchmark may leave an incomplete run directory for inspection. The default CPU experiment uses every sixth eligible forecast origin.

See [dataset attribution and preprocessing](DATASET.md).

## Evaluation design

| Split | Forecast origin range (start inclusive, end exclusive) |
|---|---|
| Training | 2013-03-01 to 2015-07-01 |
| Validation | 2015-07-01 to 2016-01-01 |
| Calibration | 2016-01-01 to 2016-09-01 |
| Test | 2016-09-01 to 2017-03-01 |

An origin is included only if both targets are genuinely observed, the 48-hour history exists, and the latest target precedes that split's end. A later split may use earlier observed history, as in real forecasting; no future weather or pollution is fed in. Training statistics are fitted solely in training. The validation period chooses the best learned model separately for each horizon; calibration residuals determine nominal 90% individual forecast intervals, and test data are held out.

The measured test metrics are MAE, RMSE, R², high-concentration subset MAE, and interval coverage in raw pollutant units. The calibration intervals are empirical diagnostics; temporal dependence and distribution shift mean nominal conformal coverage is not a guarantee.

## Limitations

One historical Beijing dataset, known sites, fixed chronological split, small CPU-scale neural networks, no live deployment or future weather forecast input. Results should not be generalized to India, other stations, recent conditions, clinical or health decisions. The project does not claim a state-of-the-art model. AI assistance was used to prepare and test this reference implementation. Review the code and conduct your own extensions before presenting it as personal work.

### Calibration-period robustness audit (AI-assisted, 2026-12-25)

Reproduce a strictly chronological comparison of fixed versus causal 28-day rolling residual intervals:

```bash
python -m aircast.calibration_audit --out runs/calibration_audit.json
python -m unittest discover -s tests -p test_calibration_audit.py -v
python -m unittest discover -s tests -p test_diagnostic_isolation.py -v
```

Both calibration and temporal audit entry points now prepare only the historical grid before September 2016 (`include_test=False`). The preprocessing function works with valid pre-test-only frames, and the audit entry points do not construct final-test features or labels. The CLI still verifies and parses the complete official archive, so this is preprocessing isolation, not a claim that the archive never contains final-test rows. The benchmark still uses all four chronological splits. An empty required split raises a descriptive error instead of a bare assertion.

The five calibration-audit regression tests use the same standard-library unittest discovery as GitHub Actions, with no pytest dependency. They cover finite-sample rank, realized-label timing, leakage, fallback/history window and shared forecast origins. The official UCI archive is hash-verified; the fixed residual estimate uses Jan–Apr 2016 and the audit uses May–Aug 2016 (5,543 fit, 5,608 audit samples; 44 boundary-crossing samples excluded from fixed fit and scoring). Rolling residuals only enter the history after their labels are available at the forecast origin; 100 observations are required, otherwise the fixed width is used. The existing Sep 2016–Feb 2017 held-out test results are unchanged and were not evaluated or tuned against.

| Forecast | Fixed coverage | Rolling coverage | Fixed mean width | Rolling mean width | Fixed severe coverage | Rolling severe coverage |
|---|---:|---:|---:|---:|---:|---:|
| Persistence 6h | 95.52% | 91.62% | 117.36 | 95.77 | 65.16% | 58.06% |
| Persistence 24h | 97.49% | 91.07% | 179.89 | 142.68 | 69.23% | 40.00% |
| Boosting 6h | 97.16% | 92.01% | 122.68 | 89.79 | 43.87% | 27.10% |
| Boosting 24h | 98.57% | 91.73% | 161.43 | 121.12 | 42.31% | 3.08% |

Widths in µg/m³. Severe subgroup: observed PM2.5 ≥150 µg/m³ (155 6h and 130 24h samples). The exploratory rolling comparator improves aggregate width and proximity to nominal 90% coverage, but severely undercovers high-pollution events; **do not deploy it or interpret this as improved held-out performance**. It assumes timely observations across stations and is not a calibrated health warning. See [full measured metrics](results/calibration_audit.json).

### Temporal and station-level error diagnostic (AI-assisted)

```bash
python -m aircast.temporal_audit --out runs/temporal_audit.json
python -m unittest discover -s tests -p test_temporal_audit.py -v
```

This separate, exploratory audit contrasts the two naive baselines and the original HGB configuration, training HGB only on the original training period. It evaluates 8,417 forecast samples from July–December 2015 (the original validation period) and 5,608 samples from May–August 2016 (the calibration-period audit). The original final held-out test (September 2016–February 2017) is **not evaluated again**. The diagnostic periods have already informed earlier experiments, so neither is a new independent final test.

Paired point forecast MAE differences are computed as HGB minus persistence, retaining the exact same forecast origins, stations and horizons. One thousand seeded replicates resample contiguous seven-day blocks of forecast origin dates, retaining observations from all stations within each selected day. The 95% percentile ranges below are descriptive indicators of uncertainty with short-range serial and cross-site dependence, not formal guarantees across other dates or locations.

| Diagnostic period | Horizon | MAE difference (HGB − persistence) | 95% block-bootstrap range |
|---|---:|---:|---:|
| Validation, Jul–Dec 2015 | 6h | +0.21 | [−2.62, +3.18] |
| Validation, Jul–Dec 2015 | 24h | −2.92 | [−9.29, +5.44] |
| Calibration audit, May–Aug 2016 | 6h | −2.91 | [−4.21, −2.15] |
| Calibration audit, May–Aug 2016 | 24h | −7.53 | [−10.12, −4.59] |

All values are µg/m³; negative differences favor HGB. The historical 2015 ranges include zero, whereas 2016 audit aggregate errors are lower for HGB by 12.9% (6h) and 20.9% (24h). The model beats persistence at all 12 stations during the 2016 audit, yet the advantage is not universal: in the 2015 validation period HGB performs worse at 6h in November and December and at 24h in November. The 24-hour seasonal baseline is exactly persistence at that horizon by construction (origin + 24 − 24); it is not an independent competing prediction there.

**Severe-event diagnostic:** groups below are classified retrospectively by observed PM2.5 ≥150 µg/m³, not by information available at the forecast origin. HGB has larger severe-event MAE than persistence in all four slices despite better aggregate 2016 results.

| Diagnostic period | Horizon | Severe samples | Persistence MAE | HGB MAE |
|---|---:|---:|---:|---:|
| Validation 2015 | 6h | 1,375 | 66.46 | 97.48 |
| Validation 2015 | 24h | 1,379 | 108.49 | 187.68 |
| Calibration audit 2016 | 6h | 155 | 64.05 | 86.35 |
| Calibration audit 2016 | 24h | 130 | 108.70 | 120.13 |

The data archive is SHA-256 verified. The [recorded diagnostic report](results/temporal_audit.json) includes 240 actual group MAE rows with sample counts, eight paired bootstrap comparisons, and the software environment; [eight dedicated tests](results/temporal_audit_tests.txt) cover reproducibility, calendar gaps, pairing, invalid input, baseline identity, severity/month grouping, and diagnostic split isolation. No model is reselected and no parameter is tuned from these diagnostics. These findings motivate independent extreme-event evaluation and retain the persistence comparator rather than suggest deployment.


### Input-integrity regression check (AI-assisted)

The common preprocessing entry point now rejects duplicate, off-hour or timezone-aware timestamps, missing/duplicate required columns and non-real-numeric readings with explicit errors. Absent hourly rows remain supported and are treated as missing. Positive and negative infinity are treated as missing before any imputation or scaling; negative pollutant readings remain invalid targets. The audit records infinity and negative-pollutant counts separately from missing counts.

Before this fix, one corrupted infinite temperature reading could poison scaling and end in an unexplained assertion failure. In a synthetic 11-hour fault, the corrected pipeline matches the equivalent explicitly-missing input exactly, including valid label selection. On the hash-verified UCI data, all 368,640 station-hours before the test boundary, training target statistics, and all train/validation/calibration sample labels and origins match the predecessor exactly (39,236 / 8,417 / 11,195 samples). The actual final test period was replaced with constant placeholder readings before this comparison; no held-out model scores were recomputed. No infinities or negative pollutant readings were detected in the historical pre-test data. This is a data-integrity improvement, not a forecast accuracy claim.

```bash
python -m unittest discover -s tests -p test_input_integrity.py -v
python -m aircast.input_integrity_check
```

The second command verifies the archive SHA-256 and checks exact pre-test parity against the preceding review's preprocessing implementation (requires a Git clone containing commit `405e159fee2ebb06f04c1b2b805076b0ee870285`). It downloads the source archive into memory and stores no raw data. See [recorded verification](results/input_integrity_check.txt).
