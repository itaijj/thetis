## 0. Theory primer: prediction, suspicion, rejection, and retained risk

### Reading basis and limits of the analogy

The supplied articles motivate a predictor plus a separate selection/rejection rule:

1. **C. K. Chow (1970), “On Optimum Recognition Error and Reject Tradeoff,”**
   *IEEE Transactions on Information Theory* 16(1), 41–46, especially sections II–IV
   ([local PDF](articles/Chow-Onoptimumrecognitionandrejecttradeoff.pdf)). Rejecting
   uncertain decisions trades fewer errors for more exceptional handling, but also
   rejects some predictions that would have been correct.
2. **Ran El-Yaniv and Yair Wiener (2010), “On the Foundations of Noise-free
   Selective Classification,”** *JMLR* 11, 1605–1641, section 2, definitions 1–2
   ([local PDF](articles/el-yaniv10a.pdf)). A predictor/selection pair has coverage
   equal to its probability of acceptance and selective risk equal to average loss
   conditional on acceptance.
3. **Nontawat Charoenphakdee, Zhenghang Cui, Yivan Zhang, and Masashi Sugiyama
   (2021), “Classification with Rejection Based on Cost-sensitive Classification,”**
   *PMLR* 139; supplied arXiv version 2010.11748v5, section 2.1 and definition 1
   ([local PDF](articles/2010.11748v5.pdf)). Reject-option decisions can be expressed
   through error/rejection costs; an exact class-posterior probability estimate is
   not required by every rejection-learning method.

**Scope:** these are classification papers, not proofs about this regression pipeline.
The definitions below adapt the selection framework to regression losses. The 2010
paper's noise-free/realizable guarantees and bounded-loss assumptions do not transfer
to our noisy regression problem or its unbounded absolute loss. We do not implement
Chow's Bayes-optimal rule or the 2021 paper's cost-sensitive training algorithm.

### 0.1 What outcome are we trying to detect?

Let the frozen regressor be $f$, with prediction $\hat y=f(x)$. For a labeled row,
its absolute error is $e(x,y)=|y-f(x)|$. The task fixes the large-error cutoff from
**all supplied validation rows**:

$$
\begin{aligned}
\tau_e &= \widehat Q_{0.9}\left(\{|y_i-f(x_i)|:i\in V\}\right),\\
z(x,y) &= \mathbf{1}\{e(x,y)>\tau_e\}.
\end{aligned}
$$

Here $z=1$ is the observed **inaccurate** outcome, not the detector's prediction.
The delivered cutoff is approximately **2.135106**. Its use of full validation is a
task requirement, but it also means these labels are not defined independently of
the evaluation rows. We use a strict `>` comparison, including when errors tie.

An ideal large-error ranking would order inputs by
$p_e(x)=\Pr(|Y-f(x)|>\tau_e\mid X=x)$. This unknown probability is distinct from
expected absolute error $m(x)=\mathbb{E}[|Y-f(x)|\mid X=x]$: ranking by the chance
of exceeding one cutoff need not minimize retained MAE. This is one reason AUPRC
and risk–coverage can favor different detectors.

### 0.2 What does `inaccuracy_score` mean mathematically?

Our implemented score is a **proxy ranking**, not an estimate calibrated to equal
$p_e(x)$. Let $w(x)=U(x)-L(x)$ be the MAPIE interval width using the OOF-residual
error-scale model, and let $n(x)$ be negative Isolation Forest `score_samples`, so
larger values indicate more novelty. Each is mapped to a fixed training-reference
empirical CDF:

$$
\begin{aligned}
\widehat F_a(t) &= \frac{1}{N}\sum_{j=1}^N\mathbf{1}\{a(x_j^{\mathrm{train}})\le t\},\\
s(x) &= \frac{\widehat F_w(w(x))+\widehat F_n(n(x))}{2}.
\end{aligned}
$$

`inaccuracy_score` is $s(x)\in[0,1]$, where larger means more suspicious. For example,
**0.8 does not mean an 80% chance of a large error**. Novelty and interval width are
two different signals, not independent proofs of error. The empirical CDFs are frozen,
so a row's score does not depend on the other rows submitted with it. Fixed-reference
percentiles can saturate; they cannot recover tail severity lost by tree-based signals.
An extreme input can still be predicted accurately, and a familiar input can be inaccurate.

### 0.3 What does `is_unreliable` mean?

For calibration subset $C$ and requested review fraction $\rho=0.1$, define

$$
\begin{aligned}
\tau_s &= \widehat Q_{1-\rho}\{s(x_i):i\in C\},\\
b(x) &= \mathbf{1}\{s(x)\ge\tau_s\},\\
g(x) &= 1-b(x).
\end{aligned}
$$

The integer `is_unreliable` is $b(x)$: **1 = recommend review/rejection**,
**0 = do not flag**. It is not the true outcome $z$, and zero does not certify
accuracy. The delivered current-detector threshold is approximately **0.828275**.
The prediction CSV still supplies a numeric prediction for every row; actual
abstention or human review is a downstream policy, not something this script enforces.

**Threshold choice in one sentence:** Each detector's binary-flag threshold is the
90th percentile of its calibration-half scores, targeting 10% review, whereas the
risk–coverage curve ranks evaluation scores and discards the top k% at each point
without choosing a threshold from evaluation errors.

Equal-to-threshold scores are flagged; ties, finite samples and distribution shift
can change the actual flag rate. The error cutoff $\tau_e$, score threshold
$\tau_s$, and nominal conformal coverage are different quantities.

For intuition only, suppose accepting a large-error prediction costs $c_E$, review
costs $c_R$, and review avoids that error cost. The conditional expected losses
would be $c_E p_e(x)$ versus $c_R$, suggesting review when
$p_e(x)>c_R/c_E$ (ties are arbitrary). This is a fixed-predictor cost analogy to
the reject-option literature, **not our implemented rule**: no review costs or
calibrated $p_e$ were estimated. We use a review-budget quantile instead.

### 0.4 What is a risk–coverage curve?

Following the selective-prediction definitions, a selection rule $g(x)\in\{0,1\}$
has population coverage and selective risk

$$
\begin{aligned}
\phi(g) &= \mathbb{E}[g(X)],\\
R_\ell(f,g) &= \frac{\mathbb{E}[\ell(Y,f(X))g(X)]}{\mathbb{E}[g(X)]},
\quad \phi(g)>0.
\end{aligned}
$$

For our main plot, $\ell(y,\hat y)=|y-\hat y|$, so risk means **MAE among retained
predictions**, not error averaged over all original rows with discarded rows counted
as zero. A second plot uses $\ell=z$, the fraction of retained predictions whose
absolute error exceeds $\tau_e$.

Empirically, sort $m$ labeled evaluation rows by **ascending suspicion**,
$s_{\pi(1)}\le\cdots\le s_{\pi(m)}$. To discard the most suspicious $k\%$, retain
$r_k=\lfloor m(1-k/100)\rfloor$ rows (at least one in the plotted range), and compute

$$
\begin{aligned}
\widehat\phi_k &= \frac{r_k}{m},\\
\widehat R_{\mathrm{MAE}}(k) &= \frac{1}{r_k}\sum_{j=1}^{r_k}|y_{\pi(j)}-f(x_{\pi(j)})|,\\
\widehat R_{\mathrm{inaccurate}}(k) &= \frac{1}{r_k}\sum_{j=1}^{r_k}z_{\pi(j)}.
\end{aligned}
$$

The code evaluates k = 0, 5, …, 95 and uses stable input order to break score ties.
Rank-based truncation can split a tied-score group; a single scalar threshold cannot
always reproduce the exact same retained count. Labels calculate the reported risk,
**not which rows are discarded**. At k = 10 on our 1,000 evaluation rows, retain 900
and measure their MAE. Lower risk at the same coverage is better; throwing away more
rows is not by itself an improvement at a matched operating point. An empirical curve
need not decrease monotonically, and it is undefined if no rows are retained.

**Two meanings of coverage must not be confused:** here coverage is the fraction of
rows retained; conformal interval coverage is the fraction of targets lying inside
their intervals. They are not interchangeable. A fixed calibration threshold also
need not yield exactly the curve's 90%-retained point: the current flag rejects 10.3%
of evaluation rows, whereas the k = 10 curve point discards exactly 10%.

### 0.5 Why include a naive detector?

The naive comparator asks: **does the more elaborate score identify large errors
better than simply treating distance from the training center as suspicious?** Its
score is the RMS distance

$$
\begin{aligned}
d(x) &= \sqrt{\frac{1}{p}\sum_{j=1}^p(T_j(x)-\mu_j)^2},\\
\mu &= \frac{1}{N}\sum_{i=1}^N T(x_i^{\mathrm{train}}).
\end{aligned}
$$

$T$ is fitted on training only: numeric median imputation and standardization,
categorical mode imputation and one-hot encoding; $p$ is the transformed feature
count. The factor $1/\sqrt p$ changes scale, not Euclidean-distance ranking.
This baseline is a simple design choice, **not the winner of a search over naive
methods**. It uses no target/residual model and no conformal uncertainty; its score
is not required to lie in [0,1] and is not a probability. It is separate from the
training-mean **regression** baseline, which predicts a constant target value.

Both detectors rank the **same frozen regressor's errors** with the same inaccurate
outcome cutoff and evaluation rows. The naive flag threshold uses its own
calibration-score 90th percentile, so it gets the same nominal review budget. The
risk–coverage comparison matches retained fractions exactly, rather than assuming
the calibrated flags have identical achieved rejection rates.

This is intentionally limited: a single centroid ignores correlations and multimodal
support; irrelevant features can dominate distance; one-hot unknown categories can
hide novelty; and unusual inputs need not have large prediction errors. Thus beating
this comparator is evidence against a simple heuristic, not proof of optimality or
superiority to all novelty detectors. Its inclusion was not a new model-selection
experiment or a claim that test covariates were never inspected during this project.
