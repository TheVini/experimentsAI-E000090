# E000090 — Reservoir against GRU learning curves over the number of training sequences (Mackey-Glass, Lorenz-63, NARMA-10)

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000090 |
| Techniques | deep echo state network, GRU, ridge readout, learning curves, Mackey-Glass, Lorenz-63, NARMA-10, independent tuning draws, non-inferiority test |
| References | [1], [2], [3], [4], [5] |
| Pros / cons | + Equal tuning budget per task, arm and size (12 independent trials of 3 tuning seeds each) and 10 seeds with newly generated data, giving a full learning curve from 1 to 32 training sequences on three tasks; effects are large and the intervals narrow (Lorenz ratio 11.5, interval 7.66 to 17.3), so the sign of every comparison but the Mackey-Glass one-sequence one is clear; Shows that the popular claim that reservoirs need little data does not hold on every task: on Lorenz and NARMA-10 a tuned GRU is as good or better from one or two 1 000-step sequences, while on Mackey-Glass the reservoir stays ahead at every size from 2 sequences (ratio 0.30 to 0.75); The pre-registered rule and its non-inferiority margin were applied as written, and a bug in the verdict code that favoured the hypothesis was found and corrected before reporting; the correction and the failed-and-rerun NARMA-10 runs are disclosed / − One reservoir (3 x 100 units, 301 trained parameters) and one GRU size (hidden 64, 1 500 steps of batch 32 at every size), three synthetic benchmark tasks that a benchmark critique considers narrow, and no real data; Tuning noise: 12 random trials per cell can mis-rank configurations, and the arms tune 5 and 3 hyperparameters; at 1 sequence the Mackey-Glass interval (0.541 to 1.32) is too wide to decide non-inferiority; Training sequences of 1 000 steps and windows of 100 for the GRU define what 'k sequences' means; a different length or early stopping could move the crossing |
| Potential benefits | Gives a data-size-dependent rule for choosing between a deep echo state network and a GRU on short chaotic or nonlinear series, and shows that the small-data advantage of reservoirs depends on the task |
| Processing time | 01:17:51 |
| Conclusion | H1 is not supported: neither task satisfies the three pre-registered tests (0 of 2 tasks supported). The reservoir is not shown within 15% of the GRU with one training sequence on either task (test nRMSE ratio desn / gru: Mackey-Glass 0.845, 95% CI [0.541, 1.32], Holm p 0.162; Lorenz 2.48 [1.83, 3.36]). On Mackey-Glass the GRU never overtakes: the reservoir stays better at 16 sequences (ratio 0.745 [0.682, 0.815]) and at 32 (0.584 [0.432, 0.79], Holm p 0.008), and its median nRMSE reaches 0.0027 at 8 sequences against 0.0085 for the GRU. On Lorenz the GRU is better from the first sequence and the gap widens (ratio 2.48 at 1 sequence, 8.78 [5.66, 13.6] at 16, 11.5 [7.66, 17.3] at 32): the reservoir plateaus near 0.36 to 0.50 while the GRU falls from 0.244 to 0.027. Exploratory: on NARMA-10 the two are level at 1 sequence (1.07 [0.99, 1.15]) and the GRU is better from 2 sequences on (11.4 [8.18, 16] at 32). No run diverged (360 final runs). The task-verdict code initially counted Lorenz as supported because the string test accepted 'non-inferiority not shown' as non-inferior; I corrected the string match to the pre-registered rule (C1 must show non-inferiority) and reran the analysis, which gives 'not supported' for both tasks. The 60 NARMA-10 GRU final runs failed at start with a CUDA out-of-memory error and were rerun with the same code and seeds (the failed attempt is in the run log). |
| Concluded on | 2026-12-25 |
| Fields that may benefit | reservoir computing, recurrent networks |
| Relevance at conclusion | 2.80 |
| Relevance at last commit | 2.80 |
| DOI (Zenodo) | [10.5281/zenodo.25664454](https://doi.org/10.5281/zenodo.25664454) (all versions); v1.0.0: [10.5281/zenodo.25664455](https://doi.org/10.5281/zenodo.25664455) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000090](https://huggingface.co/datasets/Vigomba/experimentsAI-E000090) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-25 · ERS at conclusion: 2.80 · ERS at last commit: 2.80 · Total processing time: 01:17:51 (sum of all run durations in `logs/runs.jsonl`, smoke tests included; the GRU arm ran as three parallel processes, so this exceeds the wall time) · New experiment (queue of 2026-12-25) · Plan pre-registered by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000090` before the first tuning run.

## 1. Intention and hypothesis

Reservoir computing is said to need little training data because only a linear readout is trained [3], while gated recurrent networks are said to need more data to avoid overfitting; E000018-r2 compared a deep reservoir with a trained GRU at one large training-set size (5 000 steps) and the GRU was better on NARMA-10 and Lorenz, the reservoir on Mackey-Glass. The searches of 2026-12-25 found the small-data claim stated but no learning curve that varies the training length with an equal tuning budget per size [1, 2, 4]. This experiment measures the curves.

- **Tasks:** `mackey_glass` (tau 17, horizon 40), `lorenz` (Lorenz-63, horizon 16, input x, y, z, target x) and `narma10`, from E000018-r2 but generated as short independent sequences of 1 000 steps (`src/tasks.py`).
- **Training-set size k = 1, 2, 4, 8, 16, 32 independent sequences** (nested: the first k of a pool of 32 independent sequences; the reservoir state restarts at zero at the start of every sequence and its first 100 rows per sequence are not used by the readout; the GRU trains on random windows of 100 steps drawn from the k sequences).
- **Arms:** `desn` (3 stacked leaky reservoirs of 100 units, ridge readout on all layers, 301 trained parameters; treatment) and `gru` (hidden 64, AdamW, 1 500 steps, batch 32; baseline), as in E000018-r2 and E000051. The single-reservoir arm of E000018-r2 is dropped (cost).
- **Primary metric:** test nRMSE (RMSE over the standard deviation of the test target) on one fresh test sequence of 3 000 steps, scored from step 100. Each of the 10 final seeds uses a newly generated training pool, test sequence and initialization (data seeds 100000 + 100 s + j, test 100000 + 100 s + 99); a non-finite sequence is replaced by the sequence of seed + 50 (fixed in advance).
- **Tuning (equal budget, fixed before the first run):** for every (task, arm, size) 12 random-search trials with **independent** draws (own random stream), each run with 3 tuning seeds (initialization) on the nested tuning pool and scored by the mean nRMSE on one fixed validation sequence of 2 000 steps; the best configuration is used for the 10 final seeds. Ranges as in E000018-r2. The arms tune 5 and 3 hyperparameters (stated asymmetry).
- **Confirmatory family (6 tests, one Holm), tasks `mackey_glass` and `lorenz`, ratio = desn / gru on log nRMSE (Welch):**
  C1, size 1, non-inferiority: H0 ratio ≥ 1.15 (one-sided; rejecting shows the reservoir is within 15% of the GRU or better);
  C2, size 16, and C3, size 32: two-sided; "the GRU overtakes" if Holm p < 0.05 and ratio ≥ 1.10.
- **Task verdict:** *supported* if C1 is shown non-inferior and C2 and C3 both show the GRU overtaking; **H1** is supported if both tasks are supported, *partly supported* if one, *not supported* otherwise.
- **Divergence is an outcome:** a run with a non-finite nRMSE is "diverged" and scored 1.0 (predicting the mean), counted per arm, task and size.
- **Exploratory (no correction):** the ratio at every size and for NARMA-10, the learning curves (median [min, max] per size), the smallest size at which the GRU median is below the reservoir median ("crossing"), seconds per run.
- **Expectation written before the run (queue wording, not a result):** on Mackey-Glass and Lorenz the reservoir is within 15% of the GRU with one sequence and the GRU overtakes from 16 sequences on; on NARMA-10 no crossing is seen. My own prior is weaker: E000018-r2 found the GRU already better on Lorenz with abundant data, and the reservoir has 301 readout parameters against about 13 000 for the GRU, so the reservoir may be clearly better at k = 1 (which C1 allows) but the crossing may lie below 16 for Lorenz; for NARMA-10, whose target depends on the last 10 inputs, I expect the GRU to be worse at k = 1 and better with more data, a crossing.
- **Literature (two real searches, 2026-12-25):** reservoir computing is described as needing small training sets (a Lorenz setting with 400 training points [3]); LSTM and GRU are said to need more data; the Shahi et al. and Vlachas et al. comparisons do not vary training length [1, 2]; a benchmark critique warns about NARMA-10, Mackey-Glass and Lorenz [4]. No study varies the training length with an equal tuning budget per size.

## 2. Methodology

### 2.1 Models
As in E000018-r2: leaky deep echo state network (`src/models.py`; recurrent matrices uniform(-1, 1), density 0.1, rescaled to spectral radius rho; input scale `in_scale`, inter-layer scale `inter_scale`; leak; ridge `ridge`); GRU(din, 64) with a linear head, AdamW, cosine schedule, gradient clipping, loss on steps 20 to 100 of each window. The reservoir weights depend only on the seed. Reservoirs run on CPU in float64, the GRU on the GPU.

### 2.2 Search ranges (as E000018-r2)
`desn`: rho U[0.3, 1.4], in_scale log-U[0.05, 2], leak log-U[0.1, 1], ridge log-U[1e-9, 0.1], inter_scale log-U[0.1, 2]; `gru`: lr log-U[1e-3, 0.03], weight decay log-U[1e-6, 0.1], clip log-U[0.1, 10].

### 2.3 Statistics
Log nRMSE per task and size, Welch two-sided (C2, C3, exploratory) or one-sided non-inferiority (C1), 95% interval of the geometric ratio, Cohen's d (pooled SD of the logs), Holm over the 6 confirmatory tests.

### 2.4 Reproduce
```bash
cd experiments/E000090-reservoir-vs-gru-learning-curves
uv sync --frozen && bash scripts/reproduce.sh
```
No download (synthetic data).

### 2.5 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB (GRU only); uv 0.14.0; Python 3.12 (managed); torch as in `uv.lock`. The GRU is not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`). 360 final runs (180 per arm), 0 diverged. Curves in `results/curves.png`.

### 3.1 Learning curves, confirmatory tests and verdicts

Learning curves: test nRMSE median [min, max] over 10 seeds (arm desn / gru) by number of training sequences (length 1000 each)

| Task | arm | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 |
|---|---|---|---|---|---|---|---|
| mackey_glass | desn | 0.0101 [0.0047, 0.03] | 0.0036 [0.0031, 0.0075] | 0.00588 [0.0042, 0.01] | 0.00267 [0.002, 0.0031] | 0.00498 [0.004, 0.0056] | 0.00415 [0.0026, 0.011] |
| mackey_glass | gru | 0.0114 [0.0076, 0.025] | 0.0104 [0.0082, 0.022] | 0.0109 [0.009, 0.015] | 0.00852 [0.0071, 0.011] | 0.00652 [0.0059, 0.0076] | 0.00788 [0.007, 0.0086] |
| lorenz | desn | 0.504 [0.48, 0.65] | 0.528 [0.43, 0.66] | 0.385 [0.34, 0.47] | 0.412 [0.37, 0.43] | 0.36 [0.34, 0.39] | 0.392 [0.37, 0.41] |
| lorenz | gru | 0.244 [0.11, 0.36] | 0.17 [0.053, 0.24] | 0.107 [0.073, 0.21] | 0.0466 [0.027, 0.14] | 0.0327 [0.02, 0.16] | 0.0266 [0.02, 0.11] |
| narma10 | desn | 0.503 [0.48, 0.66] | 0.574 [0.54, 0.65] | 0.515 [0.48, 0.57] | 0.534 [0.49, 0.56] | 0.473 [0.44, 0.51] | 0.485 [0.39, 0.67] |
| narma10 | gru | 0.502 [0.42, 0.51] | 0.412 [0.37, 0.47] | 0.258 [0.068, 0.38] | 0.078 [0.043, 0.16] | 0.0485 [0.029, 0.15] | 0.0381 [0.027, 0.12] |

Confirmatory (Holm over 6): ratio desn / gru; C1 = non-inferiority within 15% at 1 sequence (H0: ratio >= 1.15, one-sided), C2 and C3 = the GRU overtakes at 16 and 32 sequences (two-sided)

| Task | size | test | ratio (95% CI) | Cohen's d | p (raw) | p (Holm) | result |
|---|---|---|---|---|---|---|---|
| mackey_glass | 1 | C1 non-inferiority | 0.845 [0.541, 1.32] | -0.36 | 0.0810 | 0.1621 | non-inferiority not shown |
| mackey_glass | 16 | C2 two-sided | 0.745 [0.682, 0.815] | -3.13 | 0.0000 | 0.0000 | reservoir better |
| mackey_glass | 32 | C3 two-sided | 0.584 [0.432, 0.79] | -1.79 | 0.0028 | 0.0083 | reservoir better |
| lorenz | 1 | C1 non-inferiority | 2.48 [1.83, 3.36] | +2.98 | 0.9999 | 0.9999 | non-inferiority not shown |
| lorenz | 16 | C2 two-sided | 8.78 [5.66, 13.6] | +5.00 | 0.0000 | 0.0000 | GRU overtakes (reservoir worse) |
| lorenz | 32 | C3 two-sided | 11.5 [7.66, 17.3] | +6.07 | 0.0000 | 0.0000 | GRU overtakes (reservoir worse) |

Task verdicts (rule fixed in advance)

- mackey_glass: **not supported** (size 1: non-inferiority not shown; size 16: reservoir better; size 32: reservoir better)
- lorenz: **not supported** (size 1: non-inferiority not shown; size 16: GRU overtakes (reservoir worse); size 32: GRU overtakes (reservoir worse))

H1: **not supported** (0 of 2 tasks supported)

Exploratory (uncorrected): ratio desn / gru at every size and task (ratio < 1: the reservoir is better); crossing = smallest size at which the GRU median is below the reservoir median

| Task | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | crossing |
|---|---|---|---|---|---|---|---|
| mackey_glass | 0.845 [0.541, 1.32] | 0.355 [0.276, 0.455] | 0.553 [0.455, 0.672] | 0.301 [0.266, 0.342] | 0.745 [0.682, 0.815] | 0.584 [0.432, 0.79] | none |
| lorenz | 2.48 [1.83, 3.36] | 3.53 [2.53, 4.91] | 3.5 [2.82, 4.36] | 7.2 [4.89, 10.6] | 8.78 [5.66, 13.6] | 11.5 [7.66, 17.3] | 1 |
| narma10 | 1.07 [0.99, 1.15] | 1.42 [1.33, 1.52] | 2.52 [1.71, 3.72] | 6.7 [4.83, 9.3] | 8.6 [5.91, 12.5] | 11.4 [8.18, 16] | 1 |


**Reading by the pre-registered rule:** Mackey-Glass: the reservoir is not shown within 15% of the GRU at one sequence (upper limit 1.32), and the GRU never overtakes it (the reservoir is better at 16 and 32 sequences): not supported. Lorenz: non-inferiority at one sequence is not shown (the reservoir is 2.48 times worse) although the GRU does overtake at 16 and 32 sequences: not supported, because all three tests must hold. H1 (both tasks supported) is **not supported** (0 of 2). The expectation written before the run (the reservoir within 15% at one sequence and overtaken from 16 on, no crossing on NARMA-10) was wrong on all three tasks; my own prior (GRU better on Lorenz even at small sizes, a crossing on NARMA-10) was right for Lorenz and NARMA-10 and wrong for Mackey-Glass.

### 3.2 Exploratory comparisons (uncorrected)
- NARMA-10: level at one sequence (ratio 1.07 [0.99, 1.15]); the GRU is better from two sequences (1.42 [1.33, 1.52]) and by 11.4 times at 32 sequences.
- Mackey-Glass: the reservoir median reaches 0.0027 at 8 sequences while the GRU median falls only from 0.0114 to 0.0079 between 1 and 32 sequences; the reservoir curve is not monotone (0.0050 at 16 and 0.0042 at 32 against 0.0027 at 8), as expected for 10 seeds and a tuning draw per size.
- Lorenz and NARMA-10: the reservoir median stays at 0.36 to 0.57 from 1 to 32 sequences (almost no learning), the GRU falls to 0.027 and 0.038.

#### Exploratory and unexpected findings
- The claim that reservoirs need little data and gated networks need more holds only on Mackey-Glass in this setup; on Lorenz and NARMA-10 the single-sequence reservoir is no better than the GRU.
- Disclosed events: (1) the first version of the task-verdict code accepted the text 'non-inferiority not shown' as 'non-inferior' (a prefix match) and reported Lorenz as supported; the match was corrected to the pre-registered rule and the analysis rerun, giving 0 of 2; (2) the 60 NARMA-10 GRU final runs died at start with a CUDA out-of-memory error while another job was using the GPU and were rerun with the same code and seeds; the failed attempt is one extra line in `logs/runs.jsonl`.

### 3.4 Threats to validity (design, written before the runs)
- **What the seeds vary.** The 10 final seeds vary the initialization (reservoir weights, GRU weights and batch order) and the data: a newly generated training pool and test sequence per seed, so there is no fixed split; the tasks are deterministic dynamical systems with random initial conditions, so intervals describe variation over sequences of three synthetic processes only.
- **Tuning.** For every (task, arm, size) 12 trials with independent draws, each scored on 3 tuning seeds (initialization) on one fixed tuning pool and one fixed validation sequence, so the tuned configuration can overfit those sequences, most at size 1; the arms tune 5 and 3 hyperparameters; winners at the edge of a range are reported.
- **GRU budget.** A fixed 1 500 steps of batch 32 at every size, so at size 1 the GRU sees each window many times; a different step count or early stopping for small data could change the small-size result; the GRU has about 43 times more trained parameters than the readout.
- **Sequence length.** Training sequences of 1 000 steps (900 usable rows per sequence for the reservoir); a different sequence length changes what "k sequences" means; the training size is varied by the number of sequences, not by the number of rows within one.
- **Task choice.** NARMA-10, Mackey-Glass and Lorenz-63 are standard reservoir benchmarks and the benchmark critique found [4] warns that they test narrow properties; results do not carry to other series.
- **Multiple comparisons.** Holm over the 6 confirmatory tests; everything else is exploratory.
- **Pre-registration.** Plan committed and pushed before the first tuning run; hash in `experiment.yaml`.
- **Scope.** Three synthetic tasks, one reservoir size and one GRU size, no real data, no LSTM.
- **Results-time caveats.** At one sequence the Mackey-Glass interval (0.541 to 1.32) is too wide to decide; a different GRU budget at small sizes or early stopping could narrow or reverse the small-size comparisons; the reservoir curve on Mackey-Glass is not monotone.

### 3.5 Findings registered
- **F-167 (negative):** H1 not supported; non-inferiority at one sequence is not shown on either task and on Mackey-Glass the GRU never overtakes.
- **F-168 (positive):** on Lorenz-63 the GRU is better from one sequence (2.48) and by 11.5 times at 32 sequences.
- **F-169 (null):** NARMA-10 level at one sequence then GRU better; Mackey-Glass reservoir better at every size from two sequences: the small-data advantage is task dependent.

## 4. Paper draft

**Abstract.** Reservoir computing is said to need little training data while gated recurrent networks need more, but we found no learning curve with an equal tuning budget per size. We trained a 3 x 100-unit deep echo state network (ridge readout) and a hidden-64 GRU on 1 to 32 independent sequences of 1 000 steps of Mackey-Glass, Lorenz-63 and NARMA-10, each arm tuned separately at every size (12 independent trials of 3 tuning seeds), with 10 final seeds on newly generated data. The pre-registered claim (reservoir within 15% of the GRU at 1 sequence and overtaken at 16 and 32, on both Mackey-Glass and Lorenz) is not supported: on Mackey-Glass the reservoir is never overtaken (ratio 0.58 to 0.75 at 16 and 32 sequences), and on Lorenz the GRU is better from the first sequence (ratio 2.48 rising to 11.5), as on NARMA-10 from 2 sequences. The advantage of reservoirs at small data is task dependent. Scope is three synthetic tasks, one reservoir and one GRU size.

**Discussion.** The reservoir has only 301 trained parameters, but on two of the three tasks that does not translate into a small-data advantage: a tuned GRU is as good at one sequence (NARMA-10) or already better (Lorenz) and keeps improving, while the reservoir stops improving after about four sequences. Mackey-Glass is the exception, where the reservoir is better at every size from two sequences. The results hold for one reservoir size, one GRU size, an equal tuning budget of 12 trials and three synthetic tasks.

**Conclusion.** The pre-registered claim is not supported: neither task shows both non-inferiority at one sequence and a GRU overtake at 16 and 32 sequences; the advantage of reservoirs at small data is task dependent.

## 5. Relevance score

Both dates: 2026-12-25. Scored from scratch for this experiment against the rubric anchors, re-read before scoring (N: "known method on a new dataset" = 1 and "combination not found in a documented literature search" = 3; the searches found the small-data claim and fixed-size comparisons but no learning curve with an equal tuning budget per size, a new controlled measurement of known models, scored 2.5; E: anchor 3 is |d| >= 0.5 with p < 0.05 or equivalence and anchor 5 needs 10 seeds and 2+ datasets; 10 seeds, 3 tasks and large Holm-significant effects but one model size per arm and synthetic tasks, scored 4.0; A: "gain only in a narrow toy setting" = 1 and "10% gain on a standard benchmark" = 3, a task-dependent decision rule without a model gain, scored 2.0; C: "active topic" = 3, scored 3.0). Hand computation: 0.25·2.5 + 0.25·4.0 + 0.15·3.0 + 0.10·1.25 + 0.15·2.0 + 0.10·3.0 = 0.625 + 1.000 + 0.450 + 0.125 + 0.300 + 0.300 = 2.800. ERS = **2.80** (N 2.5, E 4.0, R 3.0, T 1.25, A 2.0, C 3.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 2.5 | The two 2026-12-25 searches (snippet-level) found the claim that reservoir computing needs little data and that gated networks need more, comparisons at one training size and a benchmark critique, but no learning curve over the training length with an equal tuning budget per size: known models, a new controlled measurement. |
| E evidence | 4.0 | The pre-registered claim is not confirmed: 10 seeds with newly generated data, 3 tasks, 6 sizes, equal tuning budget per cell; Holm-significant ratios of 0.58 to 11.5 with narrow intervals (Lorenz 32 sequences 11.5 [7.66, 17.3], Cohen's d +6.07), no divergence in 360 final runs, but one reservoir, one GRU size and synthetic tasks, and the one-sequence Mackey-Glass comparison is undecided. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit f7cf6a4); one-command script; no download; 01:17:51 of summed run time over parallel processes; one verdict-code bug corrected and 60 runs repeated after a GPU out-of-memory error, both disclosed; no clean-clone run and no third-party reproduction. |
| T readiness | TRL 3 (T = 1.25) | TRL 3: laboratory comparison on synthetic series; no application. |
| A applicability | 2.0 | Practical decision rule for choosing between a reservoir and a GRU on short series: the GRU is better from one sequence on Lorenz and from two on NARMA-10 (ratio up to 11.5), the reservoir stays ahead on Mackey-Glass, so a practitioner should not assume a reservoir wins at small data; no gain on a standard benchmark. |
| C timeliness | 3.0 | Reservoir computing against gated recurrent networks and data efficiency are active topics in the 2026 papers returned by the searches. |

Search queries: "echo state network versus GRU LSTM small training data sample efficiency learning curve time series prediction"; "reservoir computing advantage limited training data compared to recurrent neural networks Mackey-Glass Lorenz NARMA training length".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: WARN

`tools/validate_ers.py` run on 2026-12-25: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000043 | 3.0 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.73 |
| E000051 | 2.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 2.5 | 2.35 |
| E000052 | 1.0 | 3.5 | 3.0 | 3 | 1.25 | 1.0 | 3.0 | 2.15 |
| E000057 | 2.0 | 4.0 | 3.0 | 3 | 1.25 | 1.5 | 3.0 | 2.60 |
| E000061 | 2.0 | 2.5 | 3.0 | 3 | 1.25 | 1.0 | 4.0 | 2.25 |
| **E000090 (this)** | 2.5 | 4.0 | 3.0 | 3 | 1.25 | 2.0 | 3.0 | 2.80 |

- WARN: R: sentence identical to E000043: "no clean-clone run and no third-party reproduction...."  [+2 more previous experiments]

<!-- END:ers-validation -->

## 6. References
1. Shahi, Fenton, Cherry (2022), LSTM and GRU against echo state networks and NVAR on chaotic series (PubMed 35755176).
2. Vlachas et al. (2019), reservoir computing against gated RNNs on Lorenz-96 and Kuramoto-Sivashinsky (arXiv:1910.05266).
3. Controlling dynamical systems to complex target states using machine learning: next-generation vs. classical reservoir computing (arXiv:2307.07195).
4. Reservoir Computing Benchmarks: a tutorial review and critique (arXiv:2405.06561).
5. E000018-r2 and E000051 (this repository), parents.
