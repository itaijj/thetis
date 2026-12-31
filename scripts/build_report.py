"""Build, execute, and export report.ipynb using the active Python environment."""
import os
import json
import re
from pathlib import Path
import sys

import nbformat as nbf
from nbclient import NotebookClient
from nbconvert import HTMLExporter

# Resolve shared configuration when invoked directly from scripts/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline_config import PROJECT_ROOT as ROOT, INACCURACY_ARTIFACT_DIR

NOTEBOOK_REPORT_URL = 'https://nbviewer.org/github/itaijj/thetis/blob/main/report.ipynb'


def add_agenda(notebook):
    """Build linked navigation from actual headings, independent of renderer slugs."""
    entries, used = [], set()
    for cell in notebook.cells:
        if cell.cell_type != 'markdown':
            continue
        lines, fence = [], None
        for line in cell.source.splitlines():
            stripped = line.lstrip()
            if stripped.startswith(('```', '~~~')):
                marker = stripped[:3]
                if fence is None:
                    fence = marker
                elif fence == marker:
                    fence = None
            match = re.match(r'^(#{2,3})\s+(.+)$', line) if fence is None else None
            if match:
                level, title = len(match[1]), match[2].strip()
                slug = 'report-' + re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')
                anchor, suffix = slug, 2
                while anchor in used:
                    anchor = f'{slug}-{suffix}'
                    suffix += 1
                used.add(anchor)
                lines.extend([f'<a id="{anchor}"></a>', ''])
                entries.append(f'{"  " if level == 3 else ""}- [{title}](#{anchor})')
            lines.append(line)
        cell.source = '\n'.join(lines)
    agenda = nbf.v4.new_markdown_cell(
        '## Agenda\n\nClick a section title to jump to it.\n\n' + '\n'.join(entries))
    notebook.cells.insert(1, agenda)


def use_hosted_notebook_links(notebook):
    """Avoid GitHub's notebook iframe resolving fragments against the repo page."""
    agenda = notebook.cells[1]
    if not agenda.source.startswith('## Agenda'):
        raise ValueError('Expected the generated agenda in cell 1')
    agenda.source = re.sub(
        r'\]\(#(report-[^)]+)\)',
        lambda match: f']({NOTEBOOK_REPORT_URL}#{match[1]})', agenda.source)
    agenda.source = agenda.source.replace(
        'Click a section title to jump to it.',
        'Section titles open the hosted report (nbviewer) at the selected section, '
        'so navigation works from GitHub’s notebook preview. '
        'For offline same-page navigation, download and open `report.html`.')


def main():
    nb = nbf.v4.new_notebook()
    settings = json.loads((INACCURACY_ARTIFACT_DIR / 'report.json').read_text())

    def md(source):
        # Narrative follows saved run settings, not potentially edited defaults.
        for token, value in {
            '{{INTERVAL_CONFIDENCE}}': f"{settings['mapie_confidence_level']:.0%}",
            '{{ERROR_QUANTILE}}': f"{settings['request_p_model_abs_errors']:g}",
            '{{FLAG_QUANTILE}}': f"{1 - settings['flag_rejection_rate']:g}",
            '{{REJECTION_RATE}}': f"{settings['flag_rejection_rate']:.0%}",
        }.items():
            source = source.replace(token, value)
        return nbf.v4.new_markdown_cell(source)

    code = nbf.v4.new_code_cell
    nb.cells = [
        md("""# Regression and prediction-inaccuracy detection

**Goal:** predict numeric `y`, and rank predictions by the likelihood of a large error.
The report imports the pipeline and reporting helpers rather than duplicating training code.
In the Pi implementation, models and thresholds were frozen before its test-file analysis.
However, the supplied earlier Gemini discussion used test-input plots for exploratory
model recommendations, so the overall project was not test-covariate-blind."""),
        md("""## Summary: evaluation first, anomaly-handling gap explicit
The task requires both finding anomalies and making sure the detector handles them.
**Current status: partially addressed, not demonstrated robust to the extreme tails.**
- We identified extreme x4 tails, broader x1, increased x3 missingness and unseen cat_a.
  Safe inference is tested, but it is not evidence that their large errors are detected.
- The current detector improves validation ranking over naive distance and reduces MAE
  when discarding suspicious predictions, but its x4 response plateaus; only 25 of 99
  actual test rows beyond 20 training SD are flagged, with no labels to judge their errors.
- The tested quantile challenger improves exploratory AUPRC, not the 10%-discard MAE,
  and it does not fix tail saturation. The current implementation is retained.
- **No further experiments are rushed into this handoff.** Section 5 records what to
  try next and how to evaluate it; the detailed theory is optional Appendix A.

**Why these signals?** OOF-residual-based interval width estimates input-dependent
error scale from held-out predictions, rather than optimistic in-sample errors. Isolation
Forest adds a complementary input-novelty signal, intended to warn when training-error
patterns may not transfer; the tail probes reveal where that intention falls short."""),
        md("""## 1. Data and split discipline
Training rows fit the models. Training-only CV tunes hyperparameters; validation chooses
the model family. For the detector, a fixed random split divides validation into 1,000
calibration rows and 1,000 evaluation rows. Test has no `y` and its rows are never used
for fitting, threshold calibration, or performance measurement. Earlier test-plot exposure
in Gemini informed exploratory planning, as disclosed below. `id` is not used as a feature."""),
        code("""from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from threadpoolctl import threadpool_limits
from reporting import (load_report, data_summary, shift_tables, shift_plot, performance,
                       performance_plot, risk_plot, novelty_plot, flag_examples)
from inaccuracy import diagnostics
from shift_stress import collect_stress_results
from predict import predict_file
from pipeline_config import (TARGET_COLUMN, ID_COLUMN,
                             PROJECT_ROOT, PREDICTIONS_FILENAME, PREDICTION_COLUMNS)
thread_limit = threadpool_limits(limits=2)
train, val, test, bundle, report, detection = load_report()
display(data_summary(train, val, test))
display(train.dtypes.rename('dtype').to_frame())
print('ID overlaps:', {'train/val': len(set(train[ID_COLUMN]) & set(val[ID_COLUMN])),
                       'train/test': len(set(train[ID_COLUMN]) & set(test[ID_COLUMN])),
                       'val/test': len(set(val[ID_COLUMN]) & set(test[ID_COLUMN]))})
display(train[[TARGET_COLUMN]].describe(percentiles=sorted({.01, .1, .5, report['request_p_model_abs_errors'], .99})))
print('Missing rates by split:')
display(pd.DataFrame({'train':train.isna().mean(), 'validation':val.isna().mean(),
                      'test':test.isna().mean()}).fillna(0).query('train > 0 or validation > 0 or test > 0'))"""),
        md("""There are 10 numeric features and two categorical features (`cat_a`, `cat_b`).
Numeric missing values use training medians; categorical missing values use training modes.
Categoricals are one-hot encoded with unseen categories ignored; ElasticNet also standardizes
numeric features. Every CV fit includes its own preprocessing.

### How test differs from training
The next analysis is descriptive only: no refitting follows it."""),
        code("""shifts, categorical_shifts = shift_tables(train, test, bundle['features'])
display(shifts.round(4))
display(categorical_shifts)
shift_plot(shifts)
plt.show()
display(Markdown('**Takeaway:** means alone hide deployment shift: test `x4` has about '
                 f"{shifts.set_index('feature').loc['x4','test_train_std_ratio']:.1f}× the training SD; "
                 '`cat_a` includes unseen E (4%), and `x3` missingness increases from 2% to 5%.'))"""),
        md("""## 2. Regression performance
We compared histogram Gradient Boosted Decision Trees, Random Forest, and ElasticNet.
Each had two random hyperparameter candidates and three identical shuffled training-only
folds (seed 42). Each winning configuration was refitted on all 8,000 training rows;
validation RMSE then selected Gradient Boosted Trees. The attempted larger search timed
out; these results come from the completed smaller search, not the default 12×5 search.
The simple regression baseline predicts the training mean for every row."""),
        code("""perf = performance(train, val, bundle)
display(perf.round(4))
performance_plot(perf)
plt.show()
rmse = perf.set_index('model').val_rmse
display(Markdown(f"**Takeaway:** Gradient Boosted Trees achieves RMSE {rmse['gradient_boosted_trees']:.3f} "
                 f"versus {rmse['mean_prediction_baseline']:.3f} for the mean baseline "
                 f"({1-rmse['gradient_boosted_trees']/rmse['mean_prediction_baseline']:.1%} lower)."))
print('Saved model parameters:')
display(bundle['regressor'].named_steps['model'].get_params())"""),
        md("""## 3. Detector construction and held-out evaluation
1. Clone the selected regression pipeline across **five training folds** to obtain out-of-fold
absolute errors. These residual predictions never use their own row in the fold fit. The model
configuration itself was previously selected by CV, so this is not fully nested CV.
2. Train a positive error-scale model on `log(max(OOF absolute error, 1e-6))`;
exponentiate its predictions. This is an uncertainty proxy, not an unbiased expected-error estimate.
3. Wrap the saved regressor with **MAPIE `SplitConformalRegressor`** and
`ResidualNormalisedScore`, using that pretrained error-scale model. Conformalize on the
calibration half of validation. Unlike ordinary constant-width split conformal intervals,
these {{INTERVAL_CONFIDENCE}} intervals vary by input.
4. Fit **Isolation Forest** on training inputs only, using a separate scaled numeric/encoded
categorical preprocessing pipeline.
5. The current detector is named **OOF-error-scaled conformal width + Isolation Forest**
(`oof_error_conformal_width+isolation_forest` in the new comparison). Its historical
saved metrics use the shorter name `combined`; this is the same unchanged detector.
The score is the equally weighted mean of training-reference percentiles of interval width
and novelty. Higher means more suspicious; it is **not** a calibrated probability.

**Flag-threshold choice (one sentence):** Each detector's binary-flag threshold is its
calibration-half score quantile {{FLAG_QUANTILE}}, targeting {{REJECTION_RATE}} review,
whereas each risk–coverage point discards the top k% of evaluation scores without
choosing a threshold from evaluation errors.

The fixed flag and the full curve are different evaluations: flags use the same saved
threshold for every new batch; the curve sweeps retained ranks on labeled evaluation
rows and uses their labels only to calculate risk. Ties and shift can change the actual
flag rate, so the fixed flag need not coincide with the exactly 10%-discard curve point.

**Inaccurate outcome:** absolute error strictly exceeds quantile {{ERROR_QUANTILE}} of errors over the
**full supplied validation set**, as requested. This outcome cutoff is distinct from the score
threshold. The error quantile defines labels, MAPIE confidence specifies a nominal coverage
target, and the rejection rate specifies a review budget; these are independent controls,
not interchangeable probabilities.

### Why this naive detector, and how was it selected?
The naive detector is **RMS distance from the training center**, chosen as a deliberately
simple, target-free benchmark of the heuristic “unusual inputs imply unreliable
predictions.” It was a single design choice, **not the winner of a validation/test search
over naive detectors**, and should not be confused with the constant training-mean
regression baseline in section 2. It asks whether learning OOF error scale and combining
it with Isolation Forest adds value beyond a cheap geometric suspicion score.

Using the exact same train-fitted novelty preprocessor, numeric values are median-imputed
and standardized; categoricals are mode-imputed and one-hot encoded. We compute the mean
transformed training vector and score a row by RMS distance to that vector (formula in
optional Appendix A.5). It uses no y, residuals, error model, or conformal intervals. Numeric scaling
avoids domination merely by measurement units; it does not solve correlation, multimodality,
or irrelevant-feature problems. Unseen one-hot categories may also hide novelty.

For fairness, both scores rank the **same regressor's errors** on the same evaluation
rows using the same task error cutoff. The naive detector gets its own calibration-only
score quantile and the same nominal review budget, while the risk–coverage curves compare
exactly matched retained fractions. This is one limited heuristic comparator, not an
optimized novelty baseline or a claim that all unusual rows are inaccurate."""),
        code("""print(f\"Inaccurate-error cutoff: {report['absolute_error_threshold']:.6f}\")
print(f\"Flag-score cutoff: {report['flag_threshold']:.6f}\")
metrics = pd.DataFrame(report['metrics'])
display(metrics.round(4))
evaluation = detection.query("split == 'evaluation'")
coverage = ((evaluation.y_actual >= evaluation.interval_lower) &
            (evaluation.y_actual <= evaluation.interval_upper)).mean()
print(f'Evaluation inaccurate prevalence / random-ranking AUPRC: {evaluation.is_inaccurate.mean():.3f}')
print(f\"Empirical coverage of nominal {report['mapie_confidence_level']:.0%} intervals on evaluation: {coverage:.3f}\")
fig, curves = risk_plot()
plt.show()
display(curves.query('discard_percent in [0,10,20,50]').round(4))
risk = curves.query("detector == 'combined'").set_index('discard_percent')
display(Markdown(f"**Takeaway:** removing the 10% most suspicious predictions lowers evaluation MAE "
                 f"from {risk.loc[0,'mae']:.3f} to {risk.loc[10,'mae']:.3f}; "
                 'the combined detector also beats the naive detector in AUROC and AUPRC.'))
naive_risk = curves.query(\"detector == 'naive_distance_from_training_center'\").set_index('discard_percent')
display(Markdown(f\"**Baseline comparison at matched coverage:** retain 900 of 1,000 evaluation rows \"
                 f\"for each detector: MAE is {risk.loc[10, 'mae']:.4f} for current versus \"
                 f\"{naive_risk.loc[10, 'mae']:.4f} for naive distance; the retained inaccurate \"
                 f\"fractions are {risk.loc[10, 'inaccurate_rate']:.2%} and \"
                 f\"{naive_risk.loc[10, 'inaccurate_rate']:.2%}, respectively. \"
                 'This uses score rankings, not the fixed binary flag.'))
fixed_rejected = int(evaluation.is_unreliable.sum())
display(Markdown(f\"**Fixed-flag operating point:** the saved threshold flags {fixed_rejected} of \"
                 f\"{len(evaluation)} evaluation rows, retaining {1-fixed_rejected/len(evaluation):.1%}; \"
                 'this is not exactly the 90%-retained curve point.'))"""),
        md("""### Flagged examples and diagnostic reasons
The following examples are chosen by highest score among **evaluation** flags, not by largest
observed error. Percentiles explain the two signals driving the flag; they are associations,
not causal explanations. `is_inaccurate=0` identifies false alarms."""),
        code("""pd.set_option('display.max_colwidth', 160)
display(flag_examples(detection).round(4))
print('Evaluation flags:', int(evaluation.is_unreliable.sum()),
      'of', len(evaluation), '; truly inaccurate among flags:',
      int(evaluation.query('is_unreliable == 1').is_inaccurate.sum()))"""),
        md("""## 4. Unlabeled test scoring and deliverable checks
The saved bundle is loaded by `predict.py`. At inference, neither actual targets nor other
rows in the input batch are needed to score a row. The test distribution may shift, so the
validation flag rate and performance need not transfer to test."""),
        code("""fig, test_details = novelty_plot(train, test, bundle)
plt.show()
predictions = pd.read_csv(PROJECT_ROOT / PREDICTIONS_FILENAME)
assert list(predictions) == PREDICTION_COLUMNS
assert len(predictions) == len(test) and predictions[ID_COLUMN].equals(test[ID_COLUMN])
assert np.isfinite(predictions[['y_pred','inaccuracy_score']]).all().all()
assert predictions.inaccuracy_score.between(0,1).all()
assert predictions.is_unreliable.isin([0,1]).all()
display(predictions.head())
display(Markdown(f"**Takeaway:** {predictions.is_unreliable.mean():.1%} of the {len(test):,} unlabeled "
                 'test rows are flagged; this is a review rate, not a measured test-error rate.'))
print('Output format, finite values, ID order, score bounds, and flags: checks passed.')"""),
        md("""### 4.1 What the inaccuracy task requires—and what tail probes establish
The requested outcome is **large prediction error**, not input unusualness:
`is_inaccurate = abs(y - y_pred) > full-validation error quantile {{ERROR_QUANTILE}}`.
The cutoff printed in section 3 defines the outcome we want to detect. At inference,
`y` is unavailable, so interval width and novelty are two proxies for that outcome;
their combined score and calibrated binary flag implement the requested two-signal
construction. The score is not a calibrated error probability.

Three different controls must not be confused: the validation-error quantile defines
inaccuracy; MAPIE's nominal {{INTERVAL_CONFIDENCE}} specifies a coverage target under
conformal assumptions; and the calibration-score quantile {{FLAG_QUANTILE}} sets a
{{REJECTION_RATE}} review budget. None promises to flag every novel input or detect
90% of inaccurate predictions. The validation AUROC/AUPRC and risk–coverage results
measure the intended error-detection objective only in that evaluation distribution.

**Stress-test design:** hold other features fixed on 256 validation feature rows and
set x4 to training mean plus 0, ±20.2, ±40.4 or ±100 training SD. Separately, rescale
1,000 rows to x4 SD ×20.2 and x1 SD ×1.39, with exactly 5% missing x3 and 4% unseen
cat_a. A marginal SD ratio of 20.2 does not mean every test row is 20.2 SD from the
training mean. These synthetic fixtures are not replicas of the test joint distribution.
The following tables are recomputed from the unchanged saved detector, without
fitting or recalibrating. See `SHIFT_STRESS.md` and `tests/test_prediction.py`."""),
        code("""stress = collect_stress_results(train, val, test, bundle)
display(Markdown('**Synthetic paired tails and combined shift:**'))
display(pd.DataFrame.from_dict(stress['synthetic_scenarios'], orient='index').round(4))
display(Markdown('**Maximum per-row absolute change from 20.2 to 100 SD, by sign:**'))
display(pd.DataFrame.from_dict(stress['max_abs_change_20_2_to_100_sd'], orient='index'))
display(Markdown('**Descriptive unlabeled real-test x4 strata:**'))
display(pd.DataFrame.from_dict(stress['unlabeled_test_x4_strata'], orient='index').round(4))
tail = stress['unlabeled_test_x4_strata'].get('abs_z>20')
if tail is not None:
    flagged = round(tail['rows'] * tail['flag_rate'])
    display(Markdown(f\"**Takeaway:** {flagged} of {tail['rows']} actual test rows beyond 20 \"
                     'training SD are flagged. These are review counts, not error labels.'))
print('Task error cutoff:', report['absolute_error_threshold'])"""),
        md("""**Observed blind spot:** on this saved bundle, predictions, interval widths,
uncertainty/novelty percentiles and combined scores have zero per-row change between
the corresponding ±20.2 and ±100 SD probes. Raw novelty means also plateau; only
about 30–35% of these synthetic tail rows are flagged. This is consistent with
terminal-region saturation in the tree-based models. Training-reference percentiles
cannot recover severity information already lost by their underlying signals.

If actual error grows deeper in the tails, these signals cannot distinguish the
increasing risk. But extreme inputs are not automatically inaccurate: **unflagged
tail rows are not demonstrated false negatives** without their true outcomes. Do
not attach original validation labels to perturbed features to estimate coverage;
the correct targets may have changed. No shifted coverage or error-detection claim
follows from safety tests. The current detector is not an out-of-support gate.

### 4.2 Installed-library alternatives: recommendations, not measured improvements
The existing **MAPIE + Isolation Forest detector is retained unchanged**. No alternative
below was selected for production. The new model-based uncertainty benchmark in section
4.3 evaluates ensemble spread and MAPIE conformalized quantile regression separately;
k-neighbor and PUNCC challengers remain proposals. Installed APIs were inspected.

| Installed library | Candidate / role | Relevance and limitation |
|---|---|---|
| scikit-learn 1.7.2 | `NearestNeighbors` k-neighbor distance; alternatively `LocalOutlierFactor(novelty=True)` | Distance-based novelty can remain sensitive beyond tree splits. Requires train-fitted scaling, feature weighting and explicit unseen-category/missingness indicators; novelty is not error probability. |
| PUNCC 0.9.3 | `LocallyAdaptiveCP` or `CQR` | A regression-appropriate alternative uncertainty component. `LocallyAdaptiveCP` is close to the current normalized-residual MAPIE approach; switching wrappers with the same tree models does not remove saturation. CQR can model asymmetric intervals, but tree quantile models can saturate too. |
| MAPIE 1.6.0 | Keep conformal wrapper; compare a different error-scale model | The underlying model and signals matter more than changing the conformal library. No wrapper alone guarantees shifted coverage. |
| cleanlab 2.9.0 | `regression.rank.get_label_quality_scores` | Useful for auditing training labels with out-of-sample predictions; requires actual labels, so it is not a direct detector for unlabeled test inputs. |
| scikit-fallback 0.2.0.post1 | `ThresholdFallbackClassifier` | A classification-probability rejection wrapper, not a drop-in regression-error score. Could wrap a separately trained inaccurate/not-inaccurate classifier, but does not supply that classifier or cure extrapolation. |
| reject 0.3.2 | `ClassificationRejector` | Classification-oriented, not a drop-in for this regression task. Its main module initially failed because `tabulate` was missing; the dependency audit now declares/pins `tabulate` and verifies the API import. |

**First challenger to evaluate:** preserve the existing point regressor, and compare a
new two-signal detector combining the existing OOF-residual uncertainty signal with
**scaled k-nearest-training-neighbor distance**, retaining raw/log distance diagnostics.
For a fixed finite training set, that distance grows as x4 moves arbitrarily far away,
unlike a terminal-leaf novelty score. Also record per-feature training-support excess,
missingness and unknown categories explicitly. A support warning should be reported
separately from the error flag unless its contribution to error detection is validated.
Simply mapping all beyond-support distances to the top empirical percentile would
again discard their relative severity; any severity-preserving transformation or
learned combination must be specified and calibrated on development data.

**Evaluation plan:** compute train-only OOF residuals and leave-self-out or cross-fitted
neighbor references, then choose the challenger/combination using development data.
Retain the same task-defined full-validation error cutoff and compare AUROC/AUPRC,
risk–coverage and inaccurate precision/recall at matched review budgets, including
labeled x4-tail subgroups and the same stress/resource tests. Since the existing
validation results have already been inspected, a fresh labeled shifted evaluation
set is needed for a clean final claim. Calibrate thresholds separately from evaluation;
do not use unlabeled test covariates to fit or calibrate this proposed challenger.
Until such evidence exists, this is a plausible improvement to tail sensitivity,
**not evidence of better inaccuracy detection**."""),
        md("""### 4.3 Executed comparison of model-based uncertainty combinations
**Frozen protocol:** keep the production point predictions, full-validation error cutoff,
1,000 calibration / 1,000 evaluation rows, and Isolation Forest fixed. Primary metric:
**evaluation AUPRC**; also inspect AUROC, retained MAE at exactly 90% coverage and
flags from each candidate's calibration-only 90th-percentile threshold. Achieved flag
rates need not match on evaluation. This is exploratory reuse of inspected validation,
not a clean new holdout; no test inputs are read by the benchmark.

`python scripts/compare_uncertainty.py` fits eight bootstrap replicas of the selected
HistGradientBoosting regressor, resampling training rows with the existing train-fitted
preprocessor fixed. Ensemble uncertainty is prediction standard deviation. It also
fits training-only lower/upper/median quantile models at 0.05/0.95/0.50 using the same
base configuration and MAPIE CQR calibrated only on calibration rows. Quantile models
supply uncertainty only: their median does not replace the production point prediction.

**Why test these alternatives?** Bootstrap spread measures sensitivity to which training
rows were sampled. Quantile width estimates conditional outcome spread, while conformal
calibration adjusts its interval scale; none guarantees sensitivity to unseen tails.

The main run uses seed 42; sensitivity runs 43 and 44 refit comparison models but
keep the original regressor, Isolation Forest, OOF scale model and split frozen.
These are not independent evaluations or a test of production-model seed uncertainty.
The benchmark evaluates all seven nonempty subsets of **OOF-error-scaled conformal
width, bootstrap ensemble SD, and raw quantile width**, each with/without Isolation
Forest, plus raw OOF scale and conformalized quantile width ablations with/without
novelty: 18 score definitions, not 18 independent methods. Every component is mapped
to its fixed training-reference percentile, then equally averaged. This changes the
novelty weight from 1/2 to 1/3 or 1/4 when adding uncertainty components; gains cannot
be attributed solely to a new component. No weights or hyperparameters were tuned.
Conformalized OOF width and raw OOF scale have identical ranking here; CQR adds a
constant width correction and likewise leaves quantile-width ranking unchanged.
They must not be counted as independent evidence or independent signals.

All new models and diagnostics are saved under `artifacts/uncertainty_comparison/`,
separately from the untouched production bundle and predictions."""),
        code("""comparison_dir = PROJECT_ROOT / 'artifacts' / 'uncertainty_comparison'
comparison = pd.read_csv(comparison_dir / 'metrics.csv')
comparison_meta = json.loads((comparison_dir / 'summary.json').read_text())
comparison_curves = pd.read_csv(comparison_dir / 'risk_coverage.csv')
comparison_tails = pd.read_csv(comparison_dir / 'tail_stress.csv')
display(comparison.round(4))
selected = list(dict.fromkeys([comparison_meta['baseline_name'],
                               comparison_meta['best_two_signal_detector'],
                               comparison_meta['best_with_novelty_detector'],
                               comparison_meta['best_exploratory_detector']]))
fig, ax = plt.subplots(figsize=(11, 4))
for name in selected:
    curve = comparison_curves.query('detector == @name')
    ax.plot(curve.coverage, curve.mae, marker='.', label=name)
ax.set(xlabel='Coverage', ylabel='Retained MAE', title='Exploratory uncertainty-combination risk–coverage')
ax.legend(fontsize=7)
fig.tight_layout()
plt.show()
display(Markdown('**Takeaway:** the best two-signal AUPRC candidate does not dominate '
                 'the current detector: retained MAE at 90% coverage is slightly worse.'))
display(pd.DataFrame([{'candidate': name, 'metric': metric,
                      'delta_95pct_low': bounds[0], 'delta_95pct_high': bounds[1]}
                     for name, metrics in comparison_meta['candidate_minus_current_95pct_bootstrap_intervals'].items()
                     for metric, bounds in metrics.items()]))
print('CQR evaluation coverage (for its quantile predictor):', comparison_meta['cqr_evaluation_coverage'])
print('Validation quantile crossing rate:', comparison_meta['validation_quantile_crossing_rate'])
display(comparison_tails.drop_duplicates('scenario')
        [['scenario', 'mean_raw_oof_error_conformal_width',
          'mean_raw_bootstrap_ensemble_std', 'mean_raw_quantile_width',
          'mean_raw_conformal_quantile_width']].round(4))
seed_tables = pd.read_csv(comparison_dir / 'seed_sensitivity.csv')
display(Markdown('**Fit-seed sensitivity (same evaluation rows):**'))
display(seed_tables.groupby('detector').auprc.agg(['mean', 'min', 'max'])
        .sort_values('mean', ascending=False).round(4))"""),
        md("""**Assessment of this run:**
- **Best two-signal AUPRC candidate:** OOF-error/conformal width + quantile width:
  AUPRC **0.3730**, AUROC **0.8185**, versus current **0.3359 / 0.7743**. Two different
  model-based signals satisfy the task's two-signal wording; input novelty is an example,
  not a mandatory component. However retained MAE at 90% coverage worsens from **0.9667
  to 0.9721**. The exploratory paired-bootstrap AUPRC-difference interval is roughly
  **[-0.0271, +0.1104]**, so an improvement is not established.
- **Best combination retaining novelty:** OOF-error/conformal width + quantile width +
  Isolation Forest: AUPRC **0.3440**, AUROC **0.7923**, retained MAE **0.9746**.
  The AUPRC gain over current is small and its exploratory interval also includes zero.
- **Best single-signal ablation:** OOF uncertainty alone: AUPRC **0.3815**, AUROC
  **0.8178**. This does **not** meet the task's at-least-two-signals requirement on its
  own. Isolation Forest dilutes its ranking in this fixed equal-weight combination;
  that does not establish that novelty is useless in shifted deployment.
- **Ensemble spread is not better here:** with Isolation Forest its AUPRC is **0.2363**;
  adding ensemble spread to current reduces AUPRC to **0.3028** at seed 42. Across fit
  seeds 42/43/44, ensemble + novelty AUPRC ranges **0.2115–0.2363**, and current + ensemble
  ranges **0.2862–0.3046**. The best two-signal pair remains OOF + quantile in all runs;
  its quantile signal is unchanged across these seeds. Eight bootstrap members and
  one fixed model configuration are not a general verdict on ensembles.
- **Quantile + novelty alone is not better:** AUPRC **0.2806** for both raw and
  conformalized width. CQR achieves **89.9%** coverage on evaluation for its own
  quantile predictor; this is neither coverage for the frozen point predictor nor
  evidence of coverage under deployment shift.
- **No tail cure:** ensemble spread and quantile/CQR widths also plateau at the
  ±20.2/±40.4/±100 SD probes. These are tree-based estimators too. Synthetic sensitivity
  does not measure actual tail error detection, and averaging percentiles cannot
  recover lost extrapolation information.

**Decision:** keep the existing implementation and production artifacts unchanged.
The OOF + quantile pair is the most promising tested two-signal challenger **by AUPRC**,
not an overall or deployment-proven winner. The current detector remains slightly better
at the 10% discard operating point among these highlighted multi-signal candidates.
The 500 paired-bootstrap intervals are uncorrected for candidate selection and omit
training/cutoff uncertainty; even intervals excluding zero do not establish a clean
post-selection superiority claim. Confirm on fresh labeled data, multiple seeds and
labeled tail subgroups. Distance-based support signals proposed above remain a separate,
unexecuted next experiment."""),
        md((ROOT / 'NEXT_STEPS.md').read_text(encoding='utf-8')),
        md("""## 6. Evaluation caveats and reproduction
- **Evaluation reuse:** the evaluation half was not used to fit/calibrate the detector or set
  the flag threshold, but the full validation split previously selected the regressor. Also,
  the required full-validation error percentile defines the outcome cutoff. These are not
  fully independent final-test results. Next: reserve an untouched labeled evaluation split,
  and use nested CV or a separate model-selection split.
- **Exploratory test exposure:** the supplied `gemini_learning/Regression for Noisy Data.pdf`
  records earlier discussion of test-input plots and model recommendations. Thus test
  covariates were known during planning, although the implemented fits and calibration
  exclude test rows. See DISCLOSURE.md for the Gemini prompts and Pi implementation disclosure.
- **No test error claims:** test has no labels. Distribution shifts include rare extreme numeric
  values, greater missingness, and unseen categories. Exchangeability can fail, so nominal
  conformal coverage is not guaranteed on shifted deployment data. Even under exchangeability,
  standard conformal coverage is marginal, not per-row or subgroup assurance.
- **Unseen categories:** all-zero encoding supports inference but may hide category novelty
  from Isolation Forest. Next: explicit unseen-category/missingness indicators and robust
  tail diagnostics; tree models can also be insensitive beyond their observed input range.
- **Limited search:** only two candidates per model were completed. Next: larger/nested search,
  convergence checks, bootstrap confidence intervals, subgroup error/coverage analysis, and
  repeating the detector evaluation over multiple splits.
- **Detector trade-off:** the fixed review budget misses many large errors and also flags
  accurate predictions. Next: choose operating points from review cost and missed-error cost
  on dedicated calibration data; compare individual signals and learned combinations.
- **OOF mismatch:** fold models use fewer training rows than the deployed model, so residual
  scale can differ. Calibration partly adjusts interval size, but does not guarantee ranking.
- **Artifacts:** all three fitted regressors and the full detector bundle are persisted locally.
  Only load trusted joblib files, and use the supplied dependency lock for reproducibility.

### Reproduce
```bash
python scripts/compare_regressors.py --n-iter 2 --folds 3
python train_inaccuracy.py
python predict.py --input test_inputs.csv --output predictions.csv
python shift_stress.py
python scripts/compare_uncertainty.py --repeat-seeds 42 43 44
python scripts/build_report.py
python -m unittest discover -s tests
```
The notebook performs analysis only; it does not retrain or overwrite model artifacts."""),
    ]
    # Keep the task-focused findings first; preserve math as optional background.
    theory = (ROOT / 'THEORY.md').read_text(encoding='utf-8')
    theory = theory.replace('## 0. Theory primer:', '## Appendix A. Optional theory primer:')
    theory = theory.replace('### 0.', '### A.')
    nb.cells.append(md(theory))
    add_agenda(nb)
    nb.metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
    # Ensure the generic `python` kernelspec launches this exact virtual environment.
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')
    os.environ['OMP_NUM_THREADS'] = '2'
    os.environ['OPENBLAS_NUM_THREADS'] = '2'
    NotebookClient(nb, timeout=180, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}}).execute()
    # HTML uses local fragments; GitHub's notebook preview needs explicit web URLs.
    html, _ = HTMLExporter().from_notebook_node(nb)
    (ROOT / 'report.html').write_text(html, encoding='utf-8')
    use_hosted_notebook_links(nb)
    nbf.write(nb, ROOT / 'report.ipynb')
    print('Saved executed report.ipynb and report.html')


if __name__ == '__main__':
    main()
