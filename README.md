# Thetis: regression and prediction reliability

Predict numeric `y` from mixed numeric/categorical features, then flag potentially
large prediction errors. **[Read the report online with working navigation](https://nbviewer.org/github/itaijj/thetis/blob/main/report.ipynb)**
for findings, plots, examples, and limitations. GitHub's notebook preview can resolve
fragment links against the repository rather than the notebook, so `report.ipynb`'s
agenda explicitly opens the selected section in nbviewer (internet required).
For local same-page navigation, download and open **`report.html`** in a browser. The main report prioritizes measured
results and short signal rationales; [the theory primer](THEORY.md) is optional Appendix A.
**Anomaly handling is only partially addressed:** safe inference is tested, but extreme
x4-tail sensitivity saturates. See [NEXT_STEPS.md](NEXT_STEPS.md) / report section 5 for
the explicit gaps and prioritized follow-up plan. No further model changes are rushed
into this handoff. `predictions.csv` contains all 3,000 test predictions in original ID order.

## Setup

Python 3.10 was used. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
python scripts/check_environment.py
```

On Windows, create a separate Windows environment with `py -3.10 -m venv .venv`
and activate with `.\.venv\Scripts\Activate.ps1`. Do not reuse a WSL environment.
`requirements.txt` lists direct dependencies, including the notebook/report tooling;
the lock pins the tested environment. `tabulate` is explicit because `reject.reject`
imports it without declaring it as an upstream dependency. The environment check
exercises real library APIs, and a test checks Python/notebook imports against the
direct dependency list.

## Predict on new data

With the saved artifacts present:

```bash
python predict.py --input test_inputs.csv --output predictions.csv
```

The script also accepts `--input data/test_inputs.csv` or another CSV path. A bare
filename not found in the current directory is resolved inside `data/`.
Input must contain at least one row, `id`, numeric columns `x0`–`x9`, and
categorical columns `cat_a`, `cat_b`; no `y` is required. Extra columns are ignored.
Output columns are exactly:

```text
id,y_pred,inaccuracy_score,is_unreliable
```

Higher scores mean more suspicious predictions, **not calibrated error probabilities**.
Flags are integers 0/1. Inference preserves input row/ID order (it does not sort IDs),
handles missing values including an entirely null `x3` and unseen categories, and
does not fit anything on the input data. Missing feature columns, including `x3`,
are rejected; missing values are different from missing columns. Input and output
must be different files. Use `--model PATH` to override the default trusted bundle
at `artifacts/inaccuracy/detector.joblib`.

## Reproduce everything

```bash
# The completed comparison used 2 candidates/model and 3 train-only CV folds.
python scripts/compare_regressors.py --n-iter 2 --folds 3
python train_inaccuracy.py
python predict.py --input test_inputs.csv --output predictions.csv
python scripts/compare_uncertainty.py --repeat-seeds 42 43 44
python scripts/build_report.py
python -m unittest discover -s tests
```

The comparison defaults to a larger 12-candidate, 5-fold search; that attempted run
timed out here. Use the explicit arguments above to reproduce the delivered results.
Production fitting uses seed 42; the uncertainty comparison also checks fit seeds 43/44.
Report generation only analyzes saved models;
it executes the notebook and saves its outputs plus an HTML export with embedded plots.
Jupyter renders the theory's `$...$` / `$$...$$` equations with its built-in MathJax;
no additional Python LaTeX parser or TeX installation is needed. The HTML export
loads MathJax from a CDN, so equation rendering there requires internet access and
JavaScript enabled. Open `report.ipynb` in Jupyter if the HTML CDN is blocked.

## Configuration

`pipeline_config.py` centralizes schema, paths, seed 42, and separate tuning/OOF
fold defaults (both 5). CLI options override training defaults; the delivered
comparison used 3 folds. Detector controls have distinct meanings:

| Setting | Default | Meaning |
|---|---|---|
| `request_p_model_abs_errors` | `0.9` | Task-defined full-validation absolute-error quantile; errors strictly above it are labeled inaccurate. |
| `MAPIE_CONFIDENCE_LEVEL` | `0.9` | Nominal marginal interval-coverage target, subject to conformal assumptions. |
| `FLAG_REJECTION_RATE` | `0.1` | Operational review budget; combined/naive flag thresholds use calibration-score quantile `1 - FLAG_REJECTION_RATE`. |

These are not equivalent probabilities. Ties, finite samples, and shift can change
the realized flag rate. Settings are persisted in the bundle/run metadata; changes
require detector retraining, prediction, and report regeneration.

## Method and results

- Exclude `id`; impute numeric/categorical features and one-hot encode categories.
  Fit preprocessing inside each CV fold; scale numeric inputs for ElasticNet.
- Tune Gradient Boosted Trees, Random Forest, and ElasticNet on `train.csv` only;
  use validation RMSE to choose the family. Save all three fitted pipelines.
- Gradient Boosted Trees validation RMSE: **1.7615**, versus **4.7579** for a
  training-mean baseline (Random Forest: 2.3601; ElasticNet: 3.7925).
- Detector signals: **MAPIE locally adaptive 90% interval width**, based on a
  positive error-scale model trained on five-fold out-of-fold residuals, plus
  **Isolation Forest novelty**. Average their fixed training-reference percentiles.
- Split validation 50/50 for detector calibration/evaluation. Define an inaccurate
  prediction as absolute error strictly above the **full-validation 90th percentile:
  2.135106**. This outcome cutoff is separate from the score flag threshold.
- **Flag threshold:** flag scores at or above the calibration-half 90th percentile
  (**0.828275**); evaluation data does not select the flag threshold.
- Evaluation AUROC: **0.7743** combined versus **0.7124** for the naive distance-from-
  training-center detector; AUPRC: **0.3359** versus **0.2401**.
  Discarding the most suspicious 10% reduces MAE from **1.0713** to **0.9667**,
  versus **0.9947** for the naive detector at the same 90% retained coverage.
- The naive detector is a single, deliberately simple training-centroid RMS-distance
  comparator—not selected by searching validation results and not the mean-target
  regression baseline. Both detectors rank the same frozen regressor's errors.
- Each binary-flag threshold is the calibration-half score's 90th percentile, targeting
  10% review; risk–coverage instead sweeps score rankings and discards the top k%
  without choosing thresholds from evaluation errors.

**Caveats:** validation previously selected the regressor, and its full errors define
the required outcome cutoff, so this is not a fully independent final test.
The supplied Gemini discussion shows that test-input plots were inspected during
exploratory model planning, before the Pi implementation; test covariates were
therefore not completely unseen during method selection. The implemented training
and calibration code never fits on test rows; Pi's test-file analysis and prediction
occurred after fitting. Test has no labels: its error and detector performance are unknown.
Distribution shift limits conformal guarantees; see the report for details.

## Contract and shift tests

```bash
python -m unittest discover -s tests -v
```

Tests load the trusted saved detector (train first if artifacts are absent). They
assert the literal column order, integer 0/1 flags in memory and CSV, finite bounded
scores, row-permutation invariance while preserving input ID order, single-row/batch
agreement, and safe missing-`x3` values/unseen categories separately and together.
Missing `x3` columns must fail clearly.

A fresh-process smoke test uses all **3,000 test rows** with a **30-second latency**
and **512 MiB peak RSS** budget. Timing includes bundle loading, CSV I/O, and inference
with two inference threads, but excludes Python/import startup; peak RSS includes
imports and native allocations for the entire child process. A 60-second subprocess
timeout prevents hangs. RSS checks run on Linux/macOS and are skipped elsewhere.
These generous regression guardrails are hardware-dependent, not production SLAs;
passing shift-safety tests does not establish predictive accuracy under shift.

### Extreme x4 tails

```bash
python shift_stress.py
```

Additional tests probe paired ±20.2/±40.4/±100-training-SD x4 values and a combined
shift with x4 SD ×20.2, x1 SD ×1.39, 5% missing x3, and 4% unseen cat_a. See
[SHIFT_STRESS.md](SHIFT_STRESS.md) for fixtures, signal summaries, and real-test strata.
**Known blind spot:** on paired probes, intervals and novelty saturate beyond
±20.2 SD; only 30–35% of those rows are flagged. Of 99 actual test rows beyond
20 training SD, only 25 are flagged. The detector is not an out-of-support gate,
and nominal conformal coverage is not established under this shift. No thresholds
or models were changed in response to these probes. The executed report sections
4.1–4.2 explain how this relates to the task's large-error definition and compare
installed-library alternatives. The recommended first challenger is k-neighbor
novelty distance plus the existing OOF error signal; it is proposed, not trained
or demonstrated superior. The current detector remains the production default.

## Model-based uncertainty comparison

The current detector is **OOF-error-scaled conformal width + Isolation Forest**;
its implementation and production predictions remain unchanged. A separate benchmark
(`scripts/compare_uncertainty.py`) evaluates bootstrap ensemble spread, quantile/CQR
width, and combinations with the current signal, with/without novelty. Report section
4.3 contains all 18 score definitions, risk–coverage, uncertainty intervals and seed
sensitivity (42/43/44, same frozen regressor and evaluation split).

| Candidate | AUPRC ↑ | AUROC ↑ | MAE at 90% coverage ↓ |
|---|---:|---:|---:|
| Current detector | 0.3359 | 0.7743 | 0.9667 |
| OOF/conformal + quantile width | **0.3730** | **0.8185** | 0.9721 |
| OOF/conformal + quantile + novelty | 0.3440 | 0.7923 | 0.9746 |
| Ensemble spread + novelty (seed 42) | 0.2363 | 0.6891 | 0.9986 |
| Quantile/CQR width + novelty | 0.2806 | 0.7357 | 0.9815 |

OOF + quantile is the best tested **two-signal candidate by AUPRC**, but the AUPRC
improvement interval includes zero and retained MAE is slightly worse. OOF alone
scores 0.3815 AUPRC but fails the two-signal requirement by itself. Tree-based ensemble
and quantile signals also saturate on the extreme x4 probes. These are exploratory
results on previously inspected validation, not proof of shifted deployment gains.
Fitted comparison models, scores and metrics are included in the separate
`artifacts/uncertainty_comparison/` directory; no alternative is promoted to production.

## AI assistance

Substantial implementation assistance was provided through Pi, with earlier
exploratory advice from Gemini. See [DISCLOSURE.md](DISCLOSURE.md) for the full
account, original prompt logs, and test-exposure clarification.

## Files and artifacts

- `scripts/compare_regressors.py`: train-only CV and model comparison.
- `train_inaccuracy.py`, `inaccuracy.py`: detector fitting, evaluation, shared inference.
- `pipeline_config.py`: task schema, filenames, paths, seed, separate CV defaults,
  and independent error-quantile, interval-confidence, and rejection-budget settings.
- `predict.py`: command-line inference; `tests/test_prediction.py`: format/invariance checks.
- `reporting.py`, `scripts/build_report.py`: imported report analysis and notebook builder.
- `artifacts/regression/`: all three fitted pipelines, selected `best_model.joblib`,
  CV results, comparison metrics/plot, and run metadata.
- `artifacts/inaccuracy/detector.joblib`: self-contained regressor, MAPIE, novelty model,
  preprocessing, score references, and threshold. Also includes evaluation metrics,
  validation diagnostics, OOF residuals, risk–coverage CSV/plot, and `report.json`.

The full `artifacts/` directory is tracked in Git, including the trained regressors,
production detector, comparison models and evaluation outputs. A clone includes the
saved models; no retraining is required to run prediction with the locked environment.
The largest artifact is the Random Forest model (about 97 MiB), below GitHub's
100 MiB per-file limit. The old `v1.zip` archive has been removed from the current tree.
The previously unsaved non-winning models were refitted from their recorded settings
and verified to reproduce the previous validation predictions; the saved winner was reused.
Only load trusted joblib files. Keep matching library versions when reloading artifacts.
