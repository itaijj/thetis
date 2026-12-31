# x4 tail stress: behavior and limitations

## Reproduce

With the trusted saved detector and supplied data present:

```bash
python -m unittest discover -s tests -v
python shift_stress.py
# Optional machine-readable capture:
python shift_stress.py > shift_stress_results.json
```

The script prints interval width, raw Isolation Forest novelty (`-score_samples`),
uncertainty/novelty percentiles, combined score, and flag rate. It also reports
per-row maximum changes between 20.2 and 100 SD and descriptive real-test strata.
Nothing is fitted, recalibrated, or saved back to the detector. Numbers below are
from the current local bundle, not universal acceptance targets for future models.

## Fixtures and assertions

- **Paired x4 tails:** use the first 256 validation feature rows, holding every
  other feature fixed. Set x4 to training mean plus z times training sample SD
  for z = 0, ±20.2, ±40.4, ±100. Each sign uses the same rows at every severity.
  These are deliberately extreme point probes, not an assertion that a 20.2×
  marginal SD means every test row is 20.2 SD from the training mean.
- **Combined shift:** use the first 1,000 validation feature rows. Rescale x4 and
  x1 to exactly 20.2× and 1.39× training sample SD, respectively, centered on their
  training means. Set exactly 50 x3 values missing (5%) and exactly 40 cat_a
  values unseen (4%), with seeded masks. This isolates specified marginal changes;
  it does not recreate the test joint distribution or its sparse tail mixture.
- **Safety and signal regression checks:** finite predictions and diagnostics;
  positive ordered intervals containing the point prediction; bounded component
  percentiles; correct equal-weight score and threshold flags; exact output schema
  and integer flags; ID order, permutation and single-row/batch invariance; no input
  mutation. For paired tails, aggregate interval width, novelty percentile and
  score must exceed the paired center baseline. Tests verify the combined fixture's
  actual SD ratios and missing/unseen counts rather than only its construction.
- **Saturation is measured, not enshrined as desirable behavior:** tests do not
  require ever-growing intervals or flag every extreme point, nor require future
  models to retain today's plateau. The report exposes that plateau as a limitation.

## Observed synthetic response

| x4 setting | Mean interval width | Mean raw novelty | Mean novelty percentile | Mean combined score | Flagged |
|---|---:|---:|---:|---:|---:|
| Training mean | 4.2593 | 0.4847 | 0.4753 | 0.4985 | 13.67% |
| −20.2 SD | 5.4331 | 0.5162 | 0.7416 | 0.7257 | 29.69% |
| +20.2 SD | 6.4520 | 0.5110 | 0.6921 | 0.7450 | 35.16% |
| −40.4 / −100 SD | 5.4331 | 0.5162 | 0.7416 | 0.7257 | 29.69% |
| +40.4 / +100 SD | 6.4520 | 0.5110 | 0.6921 | 0.7450 | 35.16% |
| Combined shift | 5.5868 | 0.5127 | 0.7202 | 0.7239 | 31.40% |

**Takeaway:** the detector responds on average, but then saturates. Predictions,
interval widths, both component percentiles, and combined scores have **zero
per-row change** from ±20.2 to ±100 SD for the corresponding sign. Raw novelty
means also remain unchanged. This is consistent with tree-based models routing
values beyond learned split boundaries into the same terminal regions. A fixed
training-reference percentile cannot recover magnitude information already lost
by its underlying signal.

Most extreme synthetic rows remain unflagged at the unchanged operational threshold.
That is not a measured false-negative rate: these feature perturbations have no
known true outcomes. It is evidence that the current flag is **not a reliable
out-of-support gate**.

## Unlabeled real-test x4 strata

Training mean/SD are used to compute absolute z-scores; thresholds were not changed.

| Absolute x4 z-score | Rows | Mean interval width | Mean combined score | Flagged |
|---|---:|---:|---:|---:|
| ≤3 | 2,876 | 4.2552 | 0.5159 | 11.79% |
| (3, 10] | 16 | 4.7586 | 0.7123 | 12.50% |
| (10, 20] | 9 | 4.5046 | 0.6637 | 11.11% |
| >20 | 99 | 5.1459 | 0.7087 | 25.25% |

**Takeaway:** 74 of 99 actual test rows beyond 20 training SD are not flagged.
These strata vary in other features too and are small outside the center; they are
not a controlled causal comparison or evidence about prediction errors.

## What this does not establish / next steps

No test labels are available. Do not attach original validation labels to mutated
features and call that coverage: the correct target may change with x4. Neither
these tests nor nominal 90% MAPIE intervals establish 90% coverage under this shift.
Missingness and novel-category safety likewise say nothing about error quality.

Before relying on this detector for deployment, add a separately reported,
training-only feature-support/robust-tail monitor and an explicit review/abstention
policy; evaluate it against labeled shifted data and review capacity. Monitor x4
exceedances, missingness, novel categories, interval widths and flag rates together.
Any change to the combined detector or thresholds needs a new, independent labeled
evaluation. No model, threshold, or production inference behavior was changed here.
