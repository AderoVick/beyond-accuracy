---
title: "{{paper_title}}"
author: "Victor Odhiambo Adero"
date: "{{date_text}}"
doi: "{{paper_doi}}"
---

# {{paper_title}}

**Victor Odhiambo Adero** · Independent statistician  
Working paper · {{date_text}} · Methods and simulation study  
[DOI {{paper_doi}}](https://doi.org/{{paper_doi}}) · [Interactive auditor]({{base_url}}#demo) · [Code, benchmark and data]({{repo_url}})

## Abstract

Benchmark accuracy is an average, over problems, of one sampled answer to one wording of each problem. It cannot show whether a model's answer depends on how a problem is worded, whether repeated samples agree, whether the model notices that a problem has changed, or whether its stated confidence means anything, and the error bars reported with it usually treat every response as an independent observation. I propose a statistical framework with three parts: an open benchmark of {{bench_problems}} procedurally generated reasoning problems, each written in six wordings that share an answer and one minimally edited twin whose answer differs ({{bench_prompts}} prompts, every one re-solved from its text); estimators, all with the problem as the sampling unit, for accuracy, the disagreement between repeated samples, the chance that every sample is correct, the excess flip rate between wordings and the part of it that accuracy cannot show, stale answers to edited twins, and the calibration of stated confidence; and a binomial mixed model that measures wording sensitivity on the log-odds scale. I check every estimator in {{replicates_total}} simulated benchmark runs by models whose true failure processes are known, five of them with the same {{ta_steady}}% accuracy. With one sample per wording, correctness differed in {{est_phi_naive_flip_steady}}% of comparisons for a model whose true excess flip rate was {{tr_phi_unbiased_steady}}%. The proposed estimator's intervals covered the truth in {{covphi_lo}}–{{covphi_hi}}% of runs, and its test of hidden sensitivity rejected in {{rej_h_unbiased_invariant}}% of runs for a model with none. Intervals that treated responses as independent covered accuracy over all wordings in {{covnaive_all_lo}}–{{covnaive_all_hi}}% of runs; with problems as the unit, {{covcl_all_lo}}–{{covcl_all_hi}}%. Spiegelhalter's calibration test with an independent-response variance called a calibrated model miscalibrated in {{rej_ce2_iid_steady}}% of runs, against {{rej_ce2_cluster_steady}}% with a problem-clustered variance. The mixed model recovered the log-odds sensitivity with {{covsu_lo}}–{{covsu_hi}}% coverage when correctly specified, and shows why flip rates make stronger models look more robust: at {{ta_strong}}% and {{ta_brittle}}% accuracy with equal log-odds sensitivity, the weaker model's excess flip rate was {{phi_ratio_bs}} times as high. No real language model was evaluated; every result comes from simulated models with known truth. The benchmark, the scorer, the simulation and an in-browser auditor are open source.

**Keywords** · large language models, evaluation, benchmarks, robustness, prompt sensitivity, consistency, calibration, clustered standard errors, generalized linear mixed models, Monte Carlo simulation

## 1. Introduction

A language model is asked how many stickers a child has after a week of trades, and answers correctly. Is that because it can reason about running totals? The benchmark score that records the answer cannot say. The same model might answer wrongly if the problem named different children, listed the trades in another order, wrote the numbers as words, or mentioned an irrelevant fact; asked the same question twice it might answer differently; asked an edited version of the problem with one number changed, it might give the old answer, a sign that it matched the problem to one it had seen rather than worked it out; and it might state 90% confidence whether it is right or wrong. These are the reasoning failures that accuracy hides. They matter most where models are deployed on problems that users phrase in their own words, and where decisions depend on how far an answer can be trusted.

Each of these failures has been reported before, usually as a drop in accuracy under some perturbation (Section 2). This paper asks a statistical question that those reports leave open: *how should they be measured, with what error, and how large must an evaluation be to detect them?* Three problems recur. First, a drop in accuracy under rewording is a poor measure of sensitivity, because rewording can help some problems as much as it hurts others; a model can flip a tenth of its answers while its accuracy does not move. Second, the obvious alternative, the share of problems whose answer changes between two wordings, is dominated by sampling noise when each wording is sampled once: a model that samples its answers flips between two *identical* prompts as often as between two wordings. Third, responses to the same problem are correlated, through its difficulty for the model, across samples and wordings; error bars that treat thousands of responses as independent observations are too narrow, and calibration tests built the same way find miscalibration that is not there.

I make four contributions.

1. **A twin-problem benchmark** of {{bench_problems}} base problems in four families and five difficulty levels, each rendered as an original, five rewordings that keep the answer (a paraphrase, the facts in another order, new names, an irrelevant sentence, numbers in another format) and one minimally edited twin whose answer differs. Every one of the {{bench_prompts}} prompts is re-solved from its text by an independent parser. The generator is seeded, so a fresh private copy can be drawn at any time, out of reach of training data.
2. **Estimators with the problem as the unit** for accuracy, the disagreement κ between two samples of one prompt, pass^k (the chance that k samples are all correct), the excess flip rate φ between wordings, its decomposition into a systematic shift and a hidden part h that accuracy cannot show, the stale-answer rate on edited twins, and the calibration error of stated confidence, with a debiased estimator and a test that respect the clustering of responses within problems.
3. **A binomial mixed model** for wording sensitivity on the log-odds scale, which separates sensitivity from accuracy: probability-scale flip rates shrink as a model gets stronger even when its sensitivity does not.
4. **A simulation study** of {{replicates_total}} benchmark runs by models with known failure processes, which checks bias, coverage, false-alarm rates and power, including a null model with no sensitivity at all, and gives a design table for planning an evaluation.

All the results here come from simulated models whose truth is known. That is deliberate: the purpose is to show which measurements can be trusted before they are applied to real models, where the truth is never known. The tool scores real model responses in the same way (Section 3.4), and the website's auditor runs it in a browser.

A companion paper (Adero 2026) asks whether a correct final answer rests on valid reasoning, using imperfect verifiers and a small expert audit. This paper asks a complementary question that needs no verifier: whether the answer survives a change that should not matter, and changes when it should.

## 2. Related work

**Perturbation and robustness.** Behavioural testing of NLP models with families of input transformations was set out by Ribeiro et al. (2020), whose title this paper echoes. For grade-school mathematics (Cobbe et al. 2021), adding irrelevant context lowers accuracy (Shi et al. 2023), and so does changing names and numbers in templated versions of the same problems (Mirzadeh et al. 2024). Formatting changes that should be irrelevant move accuracy by large amounts (Sclar et al. 2024). These studies report changes in mean accuracy; I argue that the variance of the per-problem change carries most of the information, and give estimators for it.

**Sampling and consistency.** Language models usually sample their answers. Self-consistency aggregates several samples to improve accuracy (Wang et al. 2023). The unbiased estimator of pass@k, the chance that at least one of k samples is correct, is due to Chen et al. (2021); Yao et al. (2024) introduced pass^k, the chance that all k are, as a measure of reliability for agents. I use the same combinatorial argument for pass^k and for the disagreement κ, a U-statistic in the sense of Hoeffding (1948).

**Uncertainty in evaluations.** Dror et al. (2018) and Card et al. (2020) showed that significance testing and power are often neglected in NLP. Miller (2024) recommends clustered standard errors when benchmark questions come in groups, paired comparisons between models, and resampling answers to reduce variance. The clustered variance is the survey statistician's design effect (Kish 1965) and the working-independence sandwich of Liang and Zeger (1986). I extend the same principle from accuracy to flip rates, calibration and the mixed model, and quantify how wrong the independent-response alternatives are.

**Calibration.** Scoring rules for probability forecasts go back to Brier (1950) and Murphy (1973); Spiegelhalter (1986) gave a test of calibration based on the Brier score. The expected calibration error with binned confidence (Naeini et al. 2015; Guo et al. 2017) is biased upward in finite samples, and Kumar, Liang and Ma (2019) gave a debiased estimator of the squared calibration error. Language models can state their confidence in words (Kadavath et al. 2022; Xiong et al. 2024). All of these treat predictions as independent; when one problem contributes many responses, they are not.

**Item response models.** Item response theory (Embretson and Reise 2000) models the probability that a respondent solves an item; Polo et al. (2024) used it to evaluate language models with fewer items. Here the "respondent" is one model and the variation of interest is between wordings of an item, a random effect nested within items. The model is a binomial generalized linear mixed model (Breslow and Clayton 1993), fitted by maximum likelihood with adaptive Gauss–Hermite quadrature (Pinheiro and Bates 1995), in the pseudo-adaptive form of Rizopoulos (2012).

**Simulation studies.** The study design and performance measures follow Morris, White and Crowther (2019). The benchmark's datasheet follows Gebru et al. (2021).

## 3. The benchmark

### 3.1 Families and levels

Four families of problems have a single short answer that a program can check:

- **shop**: a running total over a week of buying, giving away, buying packs, and giving away a half or a third (answer: an integer);
- **order**: who holds a given place in a ranking stated as shuffled pairwise comparisons (a name);
- **clock**: the arrival time after a journey of several legs (a time, HH:MM);
- **clubs**: how many people belong to none, both, or exactly one of two or three overlapping clubs (an integer).

Each family has five difficulty levels, which add days, people, legs or a third club. There are 50 base problems per family and level, {{bench_problems}} in all: {{n_integer}} with integer answers, {{n_name}} with names and {{n_time}} with times. Problems run from {{words_min}} to {{words_max}} words (mean {{words_mean}}). The names are a fixed list of 40 given names from many regions; no problem refers to a real person, place, product or event. The lite subset of {{lite_problems}} problems ({{lite_prompts}} prompts) takes the first ten of every family and level.

### 3.2 Seven versions of every problem

| Version | What changes | Answer |
|---|---|---|
| original | nothing | the base answer |
| paraphrase | every sentence uses a second template; comparisons are stated in the reverse direction | same |
| reorder | the facts are shuffled into a different order | same |
| rename | new people, objects, places or clubs | same (in *order*, the renamed person) |
| distractor | one irrelevant sentence with a number or a comparison is inserted | same |
| numerals | numbers written as words; times on a 12-hour clock; ordinals as words | same |
| changed | the original wording with one number, or the asked-for place, changed | different |

The six versions that share an answer are the *wordings*; the seventh is the *edited twin*. An answer to the twin that equals the unedited problem's answer is *stale*. Every prompt carries the same instructions: reason if you wish, and end with the two lines `Answer: ...` and `Confidence: NN%`.

### 3.3 Checking every prompt

The generator (seed {{seed}}) draws each problem from its own random stream, so any problem can be regenerated alone. Each of the {{bench_prompts}} prompts was solved again *from its text alone* by regular-expression parsers that do not see the generator's state, and the design was checked at the same time: the six wordings share an answer, the twin's answer differs, no two prompts are identical, and a reordering is never the original order. There were {{validation_failures}} failures; the check runs on every change to the code. A datasheet (Gebru et al. 2021) documents composition, uses and limits.

Because the benchmark is generated, it need not be published to be used. If a public copy is suspected of leaking into a model's training data, `python -m flipaudit benchmark --seed N` draws a fresh one with the same design.

### 3.4 Scoring responses

A responses file has one JSON line per response: the prompt's `id`, the model's text, and optionally the sample number and a confidence from another source. The scorer reads the answer from the last `Answer:` line (falling back to the last line), normalises it (integers with or without separators or as English words, names, and times in 12- or 24-hour form), compares it with the gold answer and, for the twin, with the stale answer, and reads the confidence from `Confidence: NN%`. It reports how many responses had no `Answer:` line, no parseable answer, or no confidence, so that formatting failures are not mistaken for reasoning failures.

## 4. Estimands and estimators

### 4.1 Setup

The benchmark's problems are treated as a sample from a population of problems that the generator defines; every estimand is a population average, and every standard error describes how the estimate would vary over fresh draws of problems and of responses. For problem $i = 1, \dots, I$ and wording $v = 0, \dots, 5$ ($v = 0$ is the original), let $p_{iv}$ be the probability that the model answers correctly. The prompt is sampled $n_{iv}$ times with $k_{iv}$ correct answers, and $\hat p_{iv} = k_{iv}/n_{iv}$.

Every estimator below is a mean of per-problem contributions $x_i$, and its standard error is $s_x/\sqrt{I}$, the standard deviation of the contributions over the square root of the number of problems. Responses to one problem share its difficulty, so this *problem-clustered* standard error is larger than the binomial one that treats all $N = \sum_{i,v} n_{iv}$ responses as independent. The ratio of their squares is the design effect (Kish 1965). Intervals are $\pm 1.96$ standard errors.

### 4.2 Accuracy

Accuracy on the original wording is $A_0 = \mathrm{E}[p_{i0}]$, estimated by the mean of $\hat p_{i0}$; accuracy over all six wordings uses the mean of $\hat p_{iv}$ over $v$. The independent-response standard error is $\sqrt{\hat A(1-\hat A)/N}$.

### 4.3 Disagreement between samples, and pass^k

Two samples of the same prompt disagree with probability $2p(1-p)$. Its average over problems and wordings, $\kappa = \mathrm{E}[2p_{iv}(1-p_{iv})]$, measures how much a model's answers depend on chance alone. For one prompt the U-statistic $2k(n-k)/\{n(n-1)\}$ is unbiased for $2p(1-p)$; the plug-in $2\hat p(1-\hat p)$ has expectation $(1 - 1/n)\,2p(1-p)$, so it understates κ by a factor $1/n$: by a quarter with four samples.

The chance that $k$ independent samples are all correct is $\mathrm{pass}^k = \mathrm{E}[p_{iv}^k]$, estimated without bias by $\binom{k_{iv}}{k}/\binom{n_{iv}}{k}$ (the argument of Chen et al. 2021 for pass@k). It is commonly approximated by $\hat A^k$, which assumes every problem is equally hard; by Jensen's inequality $\mathrm{E}[p^k] \ge (\mathrm{E}\,p)^k$, so the approximation understates reliability when difficulty varies, and the size of the gap says how much it varies.

### 4.4 Wording sensitivity: the excess flip rate and what accuracy cannot show

For rewording $t$, let $d_{it} = p_{it} - p_{i0}$. If each version is sampled once, the two answers differ in correctness with probability

$$P(Y_{i0} \ne Y_{it}) = p_{i0}(1 - p_{it}) + p_{it}(1 - p_{i0}) = (p_{it} - p_{i0})^2 + p_{i0}(1 - p_{i0}) + p_{it}(1 - p_{it}).$$

The last two terms would be there if the two prompts were identical: they are the sampling disagreement, $(\kappa_0 + \kappa_t)/2$ on average. The first is what rewording adds. Its average,

$$\varphi_t = \mathrm{E}[d_{it}^2] = \Delta_t^2 + h_t, \qquad \Delta_t = \mathrm{E}[d_{it}], \quad h_t = \mathrm{Var}(d_{it}),$$

is the **excess flip rate**. It splits into the squared systematic shift $\Delta_t$, which a change in accuracy shows, and the **hidden sensitivity** $h_t$, which accuracy cannot show, because rewording can raise the chance of success on some problems as much as it lowers it on others. For a model with $\Delta_t = 0$ and $h_t = 0.05$, rewording adds a flip, beyond those that sampling causes, on about one problem in twenty, while its accuracy is the same in both wordings.

The one-sample flip rate, the share of problems with $Y_{i0} \ne Y_{it}$, estimates $\varphi_t + (\kappa_0 + \kappa_t)/2$, not $\varphi_t$. With $n_{iv} \ge 2$ samples, $\hat p(1-\hat p)/(n-1)$ is unbiased for $\mathrm{Var}(\hat p) = p(1-p)/n$, so

$$\hat f_{it} = (\hat p_{it} - \hat p_{i0})^2 - \frac{\hat p_{i0}(1 - \hat p_{i0})}{n_{i0} - 1} - \frac{\hat p_{it}(1 - \hat p_{it})}{n_{it} - 1}$$

is unbiased for $d_{it}^2$, and its mean over problems is unbiased for $\varphi_t$. In the same way, with $\hat d_{it} = \hat p_{it} - \hat p_{i0}$ and $\nu_{it}$ the sum of the two correction terms,

$$\hat h_t = s^2_{\hat d_t} - \bar\nu_t$$

is unbiased for $h_t$, since $\mathrm{E}[s^2_{\hat d}] = \mathrm{Var}(d) + \mathrm{E}[\nu]$. Its standard error comes from the per-problem contributions $\psi_{it} = (\hat d_{it} - \bar d_t)^2 - \nu_{it}$. Averaged over the five rewordings (problem by problem, so that the correlation between rewordings of one problem is kept), $\hat h/\mathrm{SE}$ gives a one-sided test of $h = 0$: of whether the model's success depends on the wording of a problem beyond any systematic shift. Each estimate can be negative when the truth is small; that is the price of unbiasedness, and the intervals are reported as they are.

### 4.5 Edited twins: stale answers

The edited twin differs from the original by one number or the asked-for place, and has a different answer. The **stale rate** is the share of answers to the twin that equal the unedited problem's answer: a model that recognises the problem's shape and reproduces a remembered answer, rather than working through the edit, gives stale answers. The estimate is the mean of per-problem stale proportions, with a problem-clustered standard error, alongside accuracy on the twin.

### 4.6 Calibration of stated confidence

Each response $j$ to the six wordings has stated confidence $c_j$ and correctness $y_j$, with residual $e_j = y_j - c_j$. A model is calibrated if $\mathrm{E}[Y \mid C = c] = c$. The usual expected calibration error, $\mathrm{ECE}_{15} = \sum_b (n_b/N)\,|\bar e_b|$ over 15 equal-width bins (Naeini et al. 2015; Guo et al. 2017), is a plug-in estimate and is biased upward. I use the root of the squared calibration error,

$$\mathrm{CE}_2 = \Big(\sum_b w_b\,\{\mathrm{E}[Y - C \mid C \in b]\}^2\Big)^{1/2},$$

with bins equal to the stated levels when confidence is verbalised on a coarse grid (at most 21 levels), and 15 equal-mass bins otherwise. Its square is estimated by $\sum_b w_b(\bar e_b^2 - \hat V_b)$, where $\hat V_b$ estimates the variance of the bin's mean residual (Kumar, Liang and Ma 2019 use the independent-response $\hat V_b$). Responses to one problem are correlated even given their confidence, so I also use the problem-clustered

$$\hat V_b^{\mathrm{cl}} = \frac{m_b}{m_b - 1}\,\frac{1}{n_b^2}\sum_i S_{ib}^2, \qquad S_{ib} = \sum_{j \in b,\; j \in i}(e_j - \bar e_b),$$

where $m_b$ is the number of problems with a response in bin $b$. Spiegelhalter's (1986) test of calibration uses $Z = \sum_j e_j(1 - 2c_j) / \sqrt{V}$, with $V = \sum_j (1 - 2c_j)^2 c_j(1 - c_j)$ when responses are independent and $V = \sum_i \{\sum_{j \in i} e_j(1 - 2c_j)\}^2$ with problems as clusters. Percentile bootstrap intervals for $\mathrm{CE}_2$ resample either responses or problems, {{boot}} times.

### 4.7 Wording sensitivity on the log-odds scale

The excess flip rate is a probability. A model that answers most problems correctly has few problems near $p = 1/2$, where a change in log-odds moves the probability most, so its flip rate is small even if its answers depend on wording just as much. To separate sensitivity from strength I fit the binomial mixed model

$$\mathrm{logit}\,p_{iv} = \alpha_{c(i)} + \gamma_v + b_i + u_{iv}, \qquad b_i \sim N(0, \sigma_b^2), \quad u_{iv} \sim N(0, \sigma_u^2),$$

with an intercept for each of the 20 family-and-level cells $c(i)$, systematic wording effects $\gamma_v$ ($\gamma_0 = 0$), the problem's difficulty for this model $b_i$, and the wording effect $u_{iv}$ specific to a problem. The **log-odds sensitivity** $\sigma_u$ is the standard deviation of that effect. Given $b_i$ the wordings are independent, so each problem's likelihood is a one-dimensional integral over $b_i$ of a product of six one-dimensional integrals over $u_{iv}$. The inner integrals use Gauss–Hermite quadrature; the outer one a pseudo-adaptive rule whose nodes are centred and scaled at each problem's posterior mode of $b_i$ computed once at the starting values (Rizopoulos 2012). The log-likelihood is maximised with analytic gradients built from per-problem score vectors, which also give a sandwich (problem-clustered) covariance. Standard deviations are estimated on the log scale, where their intervals are built.

## 5. Simulation study

### 5.1 Simulated models

A simulated model answers problem $i$ in wording $v$ correctly with probability

$$p_{iv} = \mathrm{expit}\{\theta - \beta_{f(i)} - \delta(\ell_i - 3) + \gamma_v + b_i + u_{iv}\},$$

with family offsets $\beta = (0, 0.3, -0.2, 0.4)$ for shop, order, clock and clubs, a level slope $\delta = 0.55$, systematic wording shifts $\gamma = (0, -0.05, -0.15, 0, -0.45, -0.25)$ for the original, paraphrase, reorder, rename, distractor and numerals ($\gamma = 0$ for the twin), $b_i \sim N(0, \sigma_b^2)$ and $u_{iv} \sim N(0, \sigma_u^2)$. The ability $\theta$ is tuned so that accuracy on the original wording equals a target. Repeated samples are independent Bernoulli draws given $p_{iv}$. On the twin, each answer is stale with probability $s$ and otherwise correct with probability $p_{i6}$. Stated confidence follows

$$\mathrm{logit}\,C = a + \lambda\{\omega\,\mathrm{logit}\,p_{iv} + (1 - \omega)\,\mathrm{logit}\,\bar p_{c,v}\} + \tau\varepsilon, \qquad \varepsilon \sim N(0, 1),$$

rounded to a 5% grid, where $\bar p_{c,v}$ is the mean success probability of wording $v$ in the problem's cell. With $a = 0$, $\lambda = 1$, $\omega = 0$, $\tau = 0$ and no rounding, confidence is exactly calibrated, but for the *kind* of problem rather than the problem itself, so the residuals of one problem's responses are correlated: the case that independent-response methods get wrong. The "mildly off" models use $a = 0.35$, $\lambda = 1$, $\omega = 0.5$, $\tau = 0.5$; the overconfident one $a = 1.2$, $\lambda = 1.4$, $\omega = 0.4$, $\tau = 0.5$.

Table 1 lists the seven models. Steady, brittle, erratic, overconfident and rare-large-flips share an accuracy of {{ta_steady}}%; *strong but brittle* has the brittle model's sensitivity at {{ta_strong}}% accuracy; the *invariant* model, whose six wordings are exchangeable ($\sigma_u = 0$, $\gamma = 0$), is the null check for every sensitivity estimate. In the rare-large-flips model, a wording's effect comes from $N(0, {{spike_sd}}^2)$ with probability {{spike_p}}% and from $N(0, {{spike_base}}^2)$ otherwise: a heavy-tailed distribution that the mixed model's normal assumption gets wrong.

**Table 1.** The simulated models and their true values. κ: two samples of one prompt disagree; pass^4: four samples all correct (in parentheses, accuracy over all wordings to the fourth power); φ and h: excess flip rate and hidden sensitivity, averaged over the five rewordings; stale: share of twin answers equal to the unedited answer; CE₂: calibration error in percentage points.

{{table_profiles_md}}

ᵃ Standard deviation of the two-component mixture.

### 5.2 Design

The main design simulates {{reps}} runs of each of the six non-null models on 1,000 problems (50 per cell), seven versions and four samples per prompt: 28,000 responses per run. A design study varies the number of problems (200 or 1,000) and of samples per prompt (2, 4 or 8) for the steady and brittle models, {{design_reps}} runs per size. The invariant model is run {{reps}} times at 1,000 × 4 and 200 × 2. Every run applies every estimator in Section 4, with {{boot}} bootstrap resamples for calibration; the mixed model is fitted in the first {{glmm_reps}} runs of each model at the main size. In all, {{replicates_total}} runs. Each run's random numbers are seeded by model, size and run number.

The true value of every estimand comes from a separate Monte Carlo draw of {{truth_n}} problems per model, using the exact expressions in $p_{iv}$ (for example $\mathrm{E}[2p(1-p)]$ for κ and $\mathrm{E}[(p_{it} - p_{i0})^2]$ for φ), so its error is negligible beside the study's. Performance measures follow Morris, White and Crowther (2019): bias and its Monte Carlo standard error, the empirical standard error, the ratio of the mean model-based standard error to the empirical one, coverage of nominal 95% intervals with its Monte Carlo standard error (about 0.7 points at {{reps}} runs), and the rejection rate of each test at the 5% level.

## 6. Results

### 6.1 What accuracy does not show

![Six simulated models on five measures.](../figures/fig1_profiles.png)

*Figure 1. True values (markers) and the middle 95% of estimates from {{reps}} simulated runs (bars) for six models on five measures. Five of the models have the same accuracy.*

Figure 1 shows the point of the exercise. On accuracy, five of the six models cannot be told apart. On the other four measures they can, and the estimates are precise enough to tell them apart in a single run: the excess flip rate is {{tr_phi_unbiased_brittle}}% for the brittle model and {{tr_phi_unbiased_steady}}% for the steady one; the erratic model's samples disagree {{tkappa_erratic}}% of the time, against {{tkappa_steady}}% for the steady one, because its problems are more uniformly near the edge of its ability ($\sigma_b = {{sb_erratic}}$); the overconfident model's calibration error is {{tce2_overconfident}} points; and the rare-large-flips model gives the old answer to {{stale_spiky}}% of edited twins.

The gap between pass^4 and accuracy to the fourth power makes the same point about difficulty. For the steady model, four samples are all correct {{tpass4_steady}}% of the time, not the {{tpow4_steady}}% that its accuracy would suggest, because its failures are concentrated on problems it rarely solves (Table 1). For the erratic model, with difficulty spread more evenly, the two are closer: {{tpass4_erratic}}% and {{tpow4_erratic}}%.

### 6.2 Error bars: problems, not responses, are the unit

**Table 2.** Coverage (%) of nominal 95% intervals for accuracy when every response is treated as independent and with problems as the unit; the ratio of the widths of the two intervals for accuracy over all wordings; and bias (percentage points) and coverage of the disagreement κ and of pass^4. Main design.

{{table_accuracy_md}}

Treating responses as independent gave intervals for accuracy on the original wording that covered in {{covnaive_acc_lo}}–{{covnaive_acc_hi}}% of runs, and for accuracy over all six wordings in {{covnaive_all_lo}}–{{covnaive_all_hi}}% (Table 2, Figure 2). Six wordings of one problem add little information about the population of problems, so pooling them sixfold overstates precision most. The problem-clustered intervals were {{wratio_lo}} to {{wratio_hi}} times as wide and covered in {{covcl_lo}}–{{covcl_hi}}% of runs, except for the erratic model's accuracy over all wordings, where coverage was {{cov_acc_all_cluster_erratic}}%. That excess is a property of the benchmark's design, not of the estimator: problems are allocated equally to the 20 family-and-level cells, so the differences between cells, which the clustered variance counts, do not vary from run to run. They matter only when the variation between problems within a cell is small, as it is for the erratic model; a variance computed within cells would remove it.

The plug-in estimate of κ was biased by about −{{kappa_plug_rel}}% for every model, as Section 4.3 predicts for four samples; the U-statistic was unbiased with coverage near 95%. The accuracy-based approximation to pass^4 understated it by 10 to 24 points; the unbiased estimator had no detectable bias.

![Coverage of intervals that treat responses as independent and of intervals with problems as the unit.](../figures/fig3_inference.png)

*Figure 2. Left: coverage of nominal 95% intervals, responses treated as independent (hollow) and problems as the unit (filled). Right: for the calibrated steady model, how often Spiegelhalter's test rejects and how often the bootstrap interval for CE₂ excludes zero.*

### 6.3 Flip rates: separating rewording from sampling

**Table 3.** The excess flip rate φ (expressed as a percentage), its bias in percentage points with Monte Carlo SE, the ratio of model to empirical standard error, and coverage; the mean one-sample flip rate; the hidden sensitivity h and how often its test rejects at 5%; and the systematic shift Δ (percentage points) with coverage. Main design; averages over the five rewordings.

{{table_sensitivity_md}}

The one-sample flip rate was between {{est_phi_naive_flip_strong}}% and {{est_phi_naive_flip_erratic}}% for the six models, and {{est_phi_naive_flip_invariant}}% for the invariant model, whose wordings change nothing (Table 3, Figure 3). It ranked the erratic model, which is barely sensitive to wording, as the most sensitive of all. Its expectation, $\varphi + (\kappa_0 + \kappa_t)/2$, is dominated by the sampling term, so it measures how often the model's answers are a coin flip, not how much they depend on wording.

![The one-sample flip rate split into the excess flip rate and the sampling disagreement.](../figures/fig2_flip_rates.png)

*Figure 3. The mean one-sample flip rate of each model (bar length) and its two parts: the excess flip rate φ that rewording causes (coloured) and the disagreement that two samples of the same prompt would show anyway (grey).*

The unbiased estimator of φ had no detectable bias for any model (the largest, {{b_phi_unbiased_brittle}} points, is within two Monte Carlo standard errors), model-based standard errors within 4% of the empirical ones, and coverage of {{covphi_lo}}–{{covphi_hi}}%. For the invariant model, whose true φ is zero, coverage was {{cov_phi_unbiased_invariant}}%. Almost all of each model's φ is hidden sensitivity: the systematic shifts of the simulated rewordings lower accuracy by 1 to 3 points on average, so the squared shifts account for only 0.02 to 0.16 points of φ (the difference between its column and h's), and h carries the rest. A study that looked only at the change in accuracy under rewording would have rated the brittle model ({{tdelta_brittle}} points) as more robust than the steady one ({{tdelta_steady}} points), while it flips nine times as many answers.

The test of $h = 0$ held its size: it rejected in {{rej_h_unbiased_invariant}}% of runs for the invariant model at 1,000 problems × 4 samples, and {{rej_h_unbiased_invariant_200x2}}% at 200 × 2. It detected the brittle, strong and rare-large-flips models in every run, and the steady and overconfident models, whose hidden sensitivity is half a point, in {{rej_h_unbiased_steady}}% and {{rej_h_unbiased_overconfident}}% of runs.

### 6.4 Calibration

**Table 4.** Calibration. CE₂ and ECE₁₅ in percentage points; the mean of the debiased CE₂ estimate with an independent-response and a problem-clustered variance; coverage (%) of bootstrap intervals that resample responses or problems; and how often Spiegelhalter's test rejects at 5% with each variance.

{{table_calibration_md}}

For the five miscalibrated models both debiased estimates were essentially unbiased, but the bootstrap that resamples responses gave intervals that covered in only {{covce2iid_lo}}–{{covce2iid_hi}}% of runs; resampling problems, {{covce2cl_lo}}–{{covce2cl_hi}}% (Table 4). The usual $\mathrm{ECE}_{15}$ is a different quantity, an L1 error in coarser bins, and for the miscalibrated models its plug-in estimate was close to its own truth.

The calibrated models show what goes wrong near zero. For the steady model the plug-in $\mathrm{ECE}_{15}$ averaged {{est_ece_plugin15_steady}} points against a truth of {{tr_ece_plugin15_steady}}, and the independent-response debiased CE₂ averaged {{est_ce2_iid_steady}}: subtracting an independent-response variance removes too little of the noise when responses are clustered. Spiegelhalter's test with that variance called the calibrated steady model miscalibrated in {{rej_ce2_iid_steady}}% of runs; with problems as clusters, {{rej_ce2_cluster_steady}}% (Figure 2). The same held for the invariant model ({{rej_ce2_iid_invariant}}% and {{rej_ce2_cluster_invariant}}%). The clustered CE₂ was close to zero on average ({{est_ce2_cluster_steady}} points), but its bootstrap interval excluded zero in {{ex0_ce2_cluster_steady}}% of runs for the steady model and {{ex0_ce2_cluster_invariant}}% for the invariant one, whose confidence takes only 20 values, one per cell, so that each bin holds all the responses of 50 problems. A percentile bootstrap is not valid when the truth is on the boundary of the parameter space; the interval measures how miscalibrated a model is once it is, and the clustered Spiegelhalter test is the one to ask whether it is.

### 6.5 How big an evaluation?

**Table 5.** Precision and power by the number of problems and of samples per prompt. Empirical standard errors in percentage points; {{design_reps}} runs per size ({{reps}} at 1,000 × 4 and for the invariant model).

{{table_design_md}}

Problems and samples buy different things (Table 5, Figure 4). Accuracy's standard error is set mostly by the number of problems: for the steady model it was {{esd_acc_cluster_steady_1000x2}} points with 1,000 problems × 2 samples and {{esd_acc_cluster_steady_200x8}} with 200 × 8, a design with fewer problems and almost as many responses. Hidden sensitivity is the opposite when it is small. The correction terms in $\hat f$ and $\hat h$ are variances of $\hat p$, which shrink with the number of samples, not of problems: the test detected the steady model's half-point of hidden sensitivity in {{rej_h_unbiased_steady_200x8}}% of runs with 200 problems × 8 samples but only {{rej_h_unbiased_steady_1000x2}}% with 1,000 × 2, and in {{rej_h_unbiased_steady_1000x8}}% with 1,000 × 8. A large sensitivity such as the brittle model's was detected in every run by every design above 200 × 2, and the precision of its φ depended on problems at least as much as on samples ({{esd_phi_unbiased_brittle_1000x2}} points at 1,000 × 2, {{esd_phi_unbiased_brittle_200x8}} at 200 × 8). Coverage of φ stayed between 93 and 97% at every size.

![Precision of φ and power of the test of hidden sensitivity by run size.](../figures/fig4_design.png)

*Figure 4. Left: empirical standard error of φ. Right: how often the test of hidden sensitivity rejects; crosses are the invariant model, for which the nominal rate is 5%.*

### 6.6 The log-odds scale

**Table 6.** The mixed model's estimate of the log-odds sensitivity $\sigma_u$: bias with Monte Carlo SE, ratio of the mean model-based and sandwich standard errors to the empirical one (on the log scale), and coverage; bias and coverage of $\sigma_b$; and the range of coverage of the five systematic effects $\gamma$. {{glmm_reps}} runs per model, main design.

{{table_glmm_md}}

Where the model is correctly specified, $\hat\sigma_u$ was nearly unbiased (at most −0.007 on values of 0.35 and 1.30), its standard errors matched the empirical ones, and its intervals covered in {{covsu_lo}}–{{covsu_hi}}% of runs (Table 6). The problem-level standard deviation $\sigma_b$ was slightly underestimated, by 0.01 to 0.04, the familiar downward bias of maximum likelihood for variance components, and its coverage was {{covsb_lo}}–{{covsb_hi}}%; the systematic effects $\gamma$ covered in {{covg_lo}}–{{covg_hi}}%.

When sensitivity comes in rare large jumps, the normal model is wrong, and its estimate converged to {{est_sigma_u_glmm_spiky}}, not to the mixture's standard deviation of {{tr_sigma_u_glmm_spiky}}; coverage was {{cov_sigma_u_glmm_spiky}}% (Figure 5, left). The sandwich standard error corrected the spread of the estimate (ratio {{ser_sigma_u_glmm_robust_spiky}} against {{ser_sigma_u_glmm_spiky}}) but not its target. The excess flip rate, which assumes nothing about the distribution of $u$, stayed unbiased for that model. The two measures are complements: $\sigma_u$ is a model-based summary that compares models of different strength, and φ measures the mean squared change in success probability across problems.

![Mixed-model estimates of the log-odds sensitivity, and the excess flip rate against accuracy for two values of it.](../figures/fig5_logit_scale.png)

*Figure 5. Left: the mixed model's estimates of $\sigma_u$ in each run, with the truth. Right: the true excess flip rate of models like the brittle one across abilities, for the steady and brittle models' $\sigma_u$; markers are the six models.*

Figure 5 (right) shows why a model-free flip rate alone would mislead a comparison of models. The brittle and strong-but-brittle models have the same log-odds sensitivity, $\sigma_u = 1.3$, yet their excess flip rates differ. The stronger model's rate is {{tr_phi_unbiased_strong}}%. The weaker model's is {{tr_phi_unbiased_brittle}}%, or {{phi_ratio_bs}} times as high. At {{ta_strong}}% accuracy, few problems lie where a shift in log-odds has a large effect. At a fixed $\sigma_u$, the flip rate rises to a peak near 50% accuracy and falls on either side. A stronger model with a lower excess flip rate has not necessarily become less sensitive to wording; it may only have moved more problems out of reach of the shift.

### 6.7 An example report

The repository includes 5,600 responses (4 to each of the {{lite_prompts}} lite prompts) written by the simulated brittle model, as text in the format a real model would produce, so that the scorer and the browser auditor can be tried. The package scored them in {{ex_secs}} seconds: accuracy {{ex_acc}}% (95% interval {{ex_acc_lo}} to {{ex_acc_hi}}), excess flip rate {{ex_phi}}% ({{ex_phi_lo}} to {{ex_phi_hi}}; truth {{tr_phi_unbiased_brittle}}), a one-sample flip rate of {{ex_naive}}%, hidden sensitivity with $p = {{ex_h_p}}$, and CE₂ {{ex_ce2}} points (truth {{tce2_brittle}}). The mixed model, fitted in {{ex_glmm_secs}} seconds, gave $\hat\sigma_u = {{ex_su}}$ ({{ex_su_lo}} to {{ex_su_hi}}; truth {{su_brittle}}). With 200 problems the intervals are wide, as Table 5 predicts, but every one contained the truth.

### 6.8 Computing time

On one of {{workers}} worker processes, all the moment estimators of Sections 4.2 to 4.5 took {{secs_moment}} seconds per run of 28,000 responses, calibration with {{boot}} bootstrap resamples {{secs_cal}} seconds, and the mixed model {{secs_glmm}} seconds ({{glmm_iter}} iterations on average). The whole study used {{cpu_hours}} CPU hours ({{wall_hours}} hours of wall time). The cost of an evaluation is the model's, not the statistics'.

## 7. Discussion and limitations

The framework rests on two ideas that are old in statistics and rare in model evaluation: that the unit of replication is the problem, not the response, and that a quantity measured with noise should be corrected for the noise before it is compared across models. Applied to flip rates, the second idea changes the conclusion, not just the error bar: the one-sample flip rate ranked a model that is barely sensitive to wording as the most sensitive of six. Applied to calibration, the first idea is the difference between a test that holds its level and one that rejects a calibrated model more often than not.

The limits are as important.

- **Simulated models only.** No real language model was evaluated. The simulation can show that an estimator recovers a truth it defines; it cannot show that real models behave like any of the profiles. Real models may have sensitivity that depends on the problem family, confidence that depends on the reasoning text, or samples that are not independent given the prompt (for example with caching or low temperatures), and each would change some results. The scorer runs on real responses; applying it to several open and commercial models, with the same problems and run sizes, is the next step.
- **Templated language.** The rewordings come from templates, so they are milder and more regular than the variation in real users' wording. They test whether a model's answer survives changes that certainly should not matter, which is a lower bound on the sensitivity a deployment will see.
- **A narrow slice of reasoning.** Four families of arithmetic and logic word problems with short answers. The estimators apply to any benchmark with several versions of each problem and binary scores; the benchmark itself does not measure reasoning in general.
- **Problems as a sample.** The standard errors describe variation over fresh draws of problems from the generator. With a fixed, stratified benchmark they are conservative where the strata differ more than the problems within them, as for the erratic model.
- **Boundaries and rare events.** Bootstrap intervals for CE₂ are not valid at zero, and Wald intervals for rare proportions with few problems undercover: the invariant model's 2% stale rate was covered in {{cov_stale_cluster_invariant_200x2}}% of runs at 200 × 2.
- **The mixed model's normality.** $\sigma_u$ summarises sensitivity well when wording effects are roughly normal and can be misleading when they are not. Comparing it with φ, or fitting a mixture, is a check.
- **Five rewordings, five tests.** Per-rewording tests multiply the chance of a false alarm; the averaged test avoids that, and per-rewording results should be adjusted, for example by the false discovery rate procedure of Benjamini and Hochberg (1995).

## 8. Recommendations

**For anyone who evaluates language models**

1. Report problems, not responses, as the unit of every standard error and test. Treating responses as independent gave "95%" intervals that covered as rarely as {{covnaive_all_lo}}% of the time.
2. Sample each prompt more than once: at least twice, preferably four times. Report the disagreement κ and pass^k with their unbiased estimators alongside accuracy; the plug-in κ is biased by $1/n$ and accuracy to the k-th power is not pass^k.
3. Measure wording sensitivity with several wordings of the same problems, and report the excess flip rate φ, its hidden part h and the test of $h = 0$. Never report a flip rate from one sample per wording; it measures sampling noise.
4. Include minimally edited twins and report the stale-answer rate. A model that answers an edited problem with the old answer is matching, not reasoning.
5. For stated confidence, report the debiased CE₂ with an interval that resamples problems, and test calibration with the problem-clustered Spiegelhalter test. Do not read a small plug-in ECE as evidence of calibration, or a non-zero one as evidence against it.
6. Plan the run (Table 5): problems buy precision for accuracy; samples per prompt buy power to detect small sensitivity.
7. Compare models of different strength on $\sigma_u$ as well as φ: a lower flip rate in a stronger model is not by itself evidence of lower sensitivity.
8. Draw a private copy of the benchmark for any evaluation whose result matters, so that the problems cannot have been seen in training.

**For organisations that buy, deploy, regulate or invest in language models**

Ask for evaluations that report, with problem-level error bars: how often answers change under rewording that should not matter, how often repeated samples agree and all k are right, how often edited problems get stale answers, and whether stated confidence is calibrated. A single accuracy number, and especially a comparison of two accuracy numbers without a paired, problem-level test, is not evidence that one model reasons more reliably than another.

## 9. Reproducibility

Everything in this paper is produced by the code in the repository from fixed seeds. `python experiments/run_study.py` runs the simulation; `summarize.py`, `export_demo.py`, `make_figures.py`, `build_paper.py` and `build_site.py` turn its output into the tables, figures, this paper and the website, filling every number in the text from the results. The package `flipaudit` scores a responses file from the command line (`python -m flipaudit score`) and has a test suite and a smoke test that run on every change. The benchmark files' SHA-256 checksums are listed in the datasheet; the full benchmark's is `{{sha_full}}`. Software: Python 3.15, NumPy 2.5, SciPy 1.18 and pandas 3.1.

**Use of AI tools.** Code, text and figures were drafted with the help of an AI assistant and checked by the author, who takes responsibility for the content.

## References

Adero, V. O. (2026). *Right answer, wrong reasoning: estimating how often correct answers rest on invalid reasoning, with imperfect verifiers and a small expert audit.* Working paper. https://doi.org/10.5281/zenodo.25578292

Benjamini, Y., and Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society, Series B*, 57(1), 289–300.

Breslow, N. E., and Clayton, D. G. (1993). Approximate inference in generalized linear mixed models. *Journal of the American Statistical Association*, 88(421), 9–25.

Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. *Monthly Weather Review*, 78(1), 1–3.

Card, D., Henderson, P., Khandelwal, U., Jia, R., Mahowald, K., and Jurafsky, D. (2020). With little power comes great responsibility. In *Proceedings of EMNLP 2020*.

Chen, M., et al. (2021). Evaluating large language models trained on code. arXiv:2107.03374.

Cobbe, K., et al. (2021). Training verifiers to solve math word problems. arXiv:2110.14168.

Dror, R., Baumer, G., Shlomov, S., and Reichart, R. (2018). The hitchhiker's guide to testing statistical significance in natural language processing. In *Proceedings of ACL 2018*.

Embretson, S. E., and Reise, S. P. (2000). *Item Response Theory for Psychologists.* Lawrence Erlbaum.

Gebru, T., Morgenstern, J., Vecchione, B., Wortman Vaughan, J., Wallach, H., Daumé III, H., and Crawford, K. (2021). Datasheets for datasets. *Communications of the ACM*, 64(12), 86–92.

Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proceedings of ICML 2017*.

Hoeffding, W. (1948). A class of statistics with asymptotically normal distribution. *Annals of Mathematical Statistics*, 19(3), 293–325.

Kadavath, S., et al. (2022). Language models (mostly) know what they know. arXiv:2207.05221.

Kish, L. (1965). *Survey Sampling.* Wiley.

Kumar, A., Liang, P., and Ma, T. (2019). Verified uncertainty calibration. In *Advances in Neural Information Processing Systems 32*.

Liang, K.-Y., and Zeger, S. L. (1986). Longitudinal data analysis using generalized linear models. *Biometrika*, 73(1), 13–22.

Miller, E. (2024). Adding error bars to evals: a statistical approach to language model evaluations. arXiv:2411.00640.

Mirzadeh, I., Alizadeh, K., Shahrokhi, H., Tuzel, O., Bengio, S., and Farajtabar, M. (2024). GSM-Symbolic: understanding the limitations of mathematical reasoning in large language models. arXiv:2410.05229.

Morris, T. P., White, I. R., and Crowther, M. J. (2019). Using simulation studies to evaluate statistical methods. *Statistics in Medicine*, 38(11), 2074–2102.

Murphy, A. H. (1973). A new vector partition of the probability score. *Journal of Applied Meteorology*, 12(4), 595–600.

Naeini, M. P., Cooper, G. F., and Hauskrecht, M. (2015). Obtaining well calibrated probabilities using Bayesian binning. In *Proceedings of AAAI 2015*.

Pinheiro, J. C., and Bates, D. M. (1995). Approximations to the log-likelihood function in the nonlinear mixed-effects model. *Journal of Computational and Graphical Statistics*, 4(1), 12–35.

Polo, F. M., Weber, L., Choshen, L., Sun, Y., Xu, G., and Yurochkin, M. (2024). tinyBenchmarks: evaluating LLMs with fewer examples. In *Proceedings of ICML 2024*.

Ribeiro, M. T., Wu, T., Guestrin, C., and Singh, S. (2020). Beyond accuracy: behavioral testing of NLP models with CheckList. In *Proceedings of ACL 2020*.

Rizopoulos, D. (2012). Fast fitting of joint models for longitudinal and event time data using a pseudo-adaptive Gaussian quadrature rule. *Computational Statistics & Data Analysis*, 56(3), 491–501.

Sclar, M., Choi, Y., Tsvetkov, Y., and Suhr, A. (2024). Quantifying language models' sensitivity to spurious features in prompt design or: how I learned to start worrying about prompt formatting. In *Proceedings of ICLR 2024*.

Shi, F., Chen, X., Misra, K., Scales, N., Dohan, D., Chi, E., Schärli, N., and Zhou, D. (2023). Large language models can be easily distracted by irrelevant context. In *Proceedings of ICML 2023*.

Spiegelhalter, D. J. (1986). Probabilistic prediction in patient management and clinical trials. *Statistics in Medicine*, 5(5), 421–433.

Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., and Zhou, D. (2023). Self-consistency improves chain of thought reasoning in language models. In *Proceedings of ICLR 2023*.

Xiong, M., Hu, Z., Lu, X., Li, Y., Fu, J., He, J., and Hooi, B. (2024). Can LLMs express their uncertainty? An empirical evaluation of confidence elicitation in LLMs. In *Proceedings of ICLR 2024*.

Yao, S., Shinn, N., Razavi, P., and Narasimhan, K. (2024). τ-bench: a benchmark for tool-agent-user interaction in real-world domains. arXiv preprint.
