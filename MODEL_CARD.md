# Model card — AirCast ML (experimental)

**Purpose:** compare learned and naive methods for 6-hour and 24-hour PM2.5 forecasts from historical observations at known Beijing monitoring sites. This is an AI-assisted educational benchmark, not a public-health warning service.

## Data and evidence

- UCI Beijing Multi-Site Air Quality: 420,768 hourly rows across 12 sites, 2013–2017. See DATASET.md for attribution.
- Forecast inputs: 48 previous hours ending exactly at the origin; historical pollutant and meteorology readings, missingness indicators, cyclic calendar encoding, site identity. No future covariates.
- Fixed origin stride: 6 hours. Training/validation/calibration/test examples 39,236 / 8,417 / 11,195 / 8,275. Samples require both target measurements.
- Feature medians and scaling plus target standardization were fitted on training only. The neural models use Huber loss in standardized log-target space, AdamW, gradient clipping, 6 epochs, and restoration of the validation-best epoch.
- Selection: lowest validation MAE per horizon **among learned models**. Persistence is a benchmark and may be preferable despite not being in this selection rule.
- Test metrics are reported in physical units. Aggregate metrics can hide site-level or high-concentration errors; consult station_metrics.csv and high_pm25_mae in metrics.csv.

## Intended use and limits

| Appropriate | Not established |
|---|---|
| Learning about temporal modeling, gradient boosting, attention and calibration | Clinical, environmental compliance or real-world public safety decisions |
| Investigating performance and distribution shift in this historical split | New city/site generalization, current Beijing or Indian forecasting |
| Re-running the controlled benchmark and testing hypotheses | Guaranteed 90% coverage under time dependence or distribution shift |

The calibration interval misses its nominal coverage in the held-out test period. This is useful evidence of temporal shift, and a reason to investigate conditional calibration rather than claim validated warning bounds. The experiment contains only one date partition and one random seed; do not claim broad superiority or state-of-the-art performance.

## Further learning

- Compare validation-selected baselines and learned models together.
- Evaluate over a second predefined rolling-origin date split, rather than tuning on the held-out test.
- Try station-disjoint splits. Hold out entire selected station identities and fit preprocessing only on training sites.
- Compare the same models without meteorology features, and assess high-concentration errors.
- Investigate rolling calibration on a separate predeclared period; report coverage, interval width and the assumptions explicitly.

No model checkpoint is included. The reproducible CLI retrains the artifacts from source.

### Calibration-only diagnostic

A separate, AI-assisted 28-day causal residual audit compared fixed and rolling intervals using Jan–Apr 2016 fit data and May–Aug 2016 audit data, with no evaluation of the original held-out test period. Rolling HGB 24h coverage was 91.73% overall but only 3.08% on observed PM2.5 ≥150 µg/m³ (130 samples). Width reduction is not evidence of safe extreme-event calibration. The rolling comparator is explicitly diagnostic and must not replace the existing model or be used for decisions. See the README and results/calibration_audit.json.

### Temporal, site and extreme-event forecast diagnostic

A separate AI-assisted audit uses July–December 2015 validation and May–August 2016 calibration-audit samples only; the final held-out test is not revisited. The original training-only HGB configuration is compared with persistence using paired seven-day moving-block bootstrap intervals, preserving within-day observations across sites. In the 2016 historical audit the aggregate MAE is lower by 2.91 µg/m³ (6h) and 7.53 µg/m³ (24h); however, both 2015 percentile intervals span zero. HGB is worse than persistence on observed PM2.5 ≥150 µg/m³ in all four earlier period/horizon slices (e.g. 2015 24h MAE 187.68 versus 108.49). The severe subset is retrospectively conditioned on the actual label and cannot directly select models online. These are descriptive results from already examined periods, not a new independent test, a global confidence guarantee, or a safety certification. The seasonal baseline equals persistence at 24h. See [full diagnostic results](results/temporal_audit.json).
