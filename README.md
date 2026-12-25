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

The result folder contains metrics, station-level diagnostics, validation curves, split counts, environment versions, and a prediction example. The recorded results in `results/` are separate from reruns. The default CPU experiment uses every sixth eligible forecast origin.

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
python -m aircast.calibration_audit --out results/calibration_audit.json
python -m pytest tests/test_calibration_audit.py
```

The official UCI archive is hash-verified; the fixed residual estimate uses Jan–Apr 2016 and the audit uses May–Aug 2016 (5,543 fit, 5,608 audit samples; 44 boundary-crossing samples excluded from fixed fit and scoring). Rolling residuals only enter the history after their labels are available at the forecast origin; 100 observations are required, otherwise the fixed width is used. The existing Sep 2016–Feb 2017 held-out test results are unchanged and were not evaluated or tuned against.

| Forecast | Fixed coverage | Rolling coverage | Fixed mean width | Rolling mean width | Fixed severe coverage | Rolling severe coverage |
|---|---:|---:|---:|---:|---:|---:|
| Persistence 6h | 95.52% | 91.62% | 117.36 | 95.77 | 65.16% | 58.06% |
| Persistence 24h | 97.49% | 91.07% | 179.89 | 142.68 | 69.23% | 40.00% |
| Boosting 6h | 97.16% | 92.01% | 122.68 | 89.79 | 43.87% | 27.10% |
| Boosting 24h | 98.57% | 91.73% | 161.43 | 121.12 | 42.31% | 3.08% |

Widths in µg/m³. Severe subgroup: observed PM2.5 ≥150 µg/m³ (155 6h and 130 24h samples). The exploratory rolling comparator improves aggregate width and proximity to nominal 90% coverage, but severely undercovers high-pollution events; **do not deploy it or interpret this as improved held-out performance**. It assumes timely observations across stations and is not a calibrated health warning. See [full measured metrics](results/calibration_audit.json).
