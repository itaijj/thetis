## 5. Anomaly-handling status and prioritized next steps

### What we found—and what remains unresolved

The task explicitly requires finding anomalies **and making sure the detector handles
them**. Successful CSV generation, imputation and finite scores are necessary, but
are not sufficient evidence of effective anomaly handling. **This requirement is
only partially addressed by the current detector.**

| Identified change | Evidence from completed work | Remaining gap |
|---|---|---|
| x4 test SD is about 20.2× training SD, with rare extreme tails | Paired probes increase mean suspicion initially, then interval width and novelty plateau from ±20.2 through ±100 training SD. Only 25 of 99 actual test rows beyond 20 SD are flagged. | Tail magnitude can grow without increasing suspicion; no labeled test outcomes establish whether these unflagged predictions are accurate. |
| x1 test SD is about 1.39× training SD | Descriptive shift analysis; represented in the combined-shift fixture. | Its individual contribution to detector error/flag behavior was not isolated. |
| x3 missingness rises from 2% to 5% | Missing-value and combined-shift checks return finite, repeatable outputs. | Imputation can hide missingness; safety does not establish large-error recall on missing rows. |
| cat_a has 4% unseen categories | Unseen-category checks and the combined-shift fixture run safely. | All-zero one-hot encoding can hide novelty; accuracy and detector recall on genuinely unseen categories are unverified. |

These are identified distributional anomalies, not proof that every affected prediction
has a large error and not a claim that every possible anomaly has been found. In
particular, the 74 unflagged extreme test rows are **not** 74 proven false negatives.

**Evaluation summary:** on the existing evaluation half, the current detector has
AUPRC 0.3359 and AUROC 0.7743, and discarding the top-scored 10% lowers MAE from
1.0713 to 0.9667 (naive distance baseline: 0.9947 at the same retained fraction).
OOF/conformal uncertainty + quantile width improves exploratory AUPRC to 0.3730,
but retained MAE is slightly worse at 0.9721 and its AUPRC improvement interval
includes zero. Ensemble/quantile alternatives also plateau on the x4 probes.
**There is no demonstrated fix for the tail blind spot, and no alternative is promoted.**

### What I would try next, in order—not implemented in this handoff

1. **Add explicit, training-fitted anomaly features before trying another conformal
   wrapper.** Compare per-feature robust tail/support-excess measurements and scaled
   nearest-training-neighbor distance, keeping raw tail severity visible rather than
   collapsing all extreme values into the same maximum empirical percentile. Record
   missing-value and unknown-category indicators before imputation/encoding. Retain
   the existing OOF error-scale signal as the model-based component. Initially expose
   support violations separately from the large-error flag; combine them only after
   evaluating the relationship to actual error. No fitting or threshold calibration
   on test rows, and no clipping away anomalies just to make a stress test pass.
2. **Evaluate the anomalies, not only the overall averages.** On labeled development
   data, report sample counts, large-error prevalence, detector precision/recall,
   retained MAE and interval coverage by x4-tail severity, missing x3, and category
   group, plus intersections where counts permit. Probe x1 and x4 separately as well
   as jointly; the completed combined fixture cannot attribute effects. Use synthetic
   feature perturbations only for sensitivity/safety checks—not error or coverage
   estimates using the original targets. For unseen-category error evaluation, use
   genuine labeled unseen groups or carefully designed category-held-out model fits,
   not relabeled features with unchanged targets. If existing labeled tails are too
   sparse, state that limitation and obtain representative labeled shifted rows.
3. **Compare combinations and review policies fairly.** Compare current, the OOF +
   quantile challenger, and an OOF + explicit-distance/anomaly challenger. Calibrate
   each review threshold on development/calibration data; report both matched-coverage
   risk curves and actual fixed-threshold precision/recall/review load. Match component
   weights when isolating signal effects, since the previous equal-component averages
   also changed novelty's weight. Do not automatically call every unusual row inaccurate.
4. **Confirm before replacing anything.** The current validation set has already been
   inspected and used for regressor selection. Use a fresh labeled evaluation set for
   the final comparison, preserving the task's original error cutoff and reporting
   uncertainty and subgroup counts. Repeat promising candidates across fit seeds,
   check permutation/batch invariance and the 3,000-row runtime/memory budget, and
   require clear evidence of improved large-error detection without unacceptable
   retained risk or review load. Keep the old detector available as the reference.

**Time-boxed decision:** stop new modeling now, retain the reproducible current
implementation, and hand off the measured limitation and this plan rather than rush
an unvalidated anomaly-handling change. A sentence or two explaining each signal,
the completed evaluations, and these unresolved findings are the main report;
mathematical background is optional reading in Appendix A / `THEORY.md`.
