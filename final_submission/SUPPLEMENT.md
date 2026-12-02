# Supplementary notes to the Group 3 paper and report (added 3 Dec 2026)

The submitted paper (`paper/paper.pdf`) and report (`report/report.pdf`) are unchanged. This file adds
what a 4+1-page paper and a 4-page report could not hold: a background primer, a method-level
discussion of the related work, a measured answer to why diffusion samples need selection more than
autoregressive (AR) samples, what the method contributes beyond its prompt, and a critical analysis of
every pipeline stage's output. Numbers carry their source; anything recomputed after the deadline says so.

Contents: [1 Background](#1-background-what-the-paper-assumes) ·
[2 Related work by method](#2-related-work-by-method) ·
[3 Why diffusion samples need selection more than AR samples](#3-why-diffusion-samples-need-selection-more-than-ar-samples) ·
[4 What the method is, beyond a prompt](#4-what-the-method-is-beyond-a-prompt) ·
[5 Critical analysis of the pipeline outputs](#5-critical-analysis-of-the-pipeline-outputs) ·
[6 Reproducing everything](#6-reproducing-everything)

---

## 1. Background: what the paper assumes

**Masked diffusion language models (DLMs).** An AR model writes one token at a time, left to right,
each conditioned on everything before it. A masked DLM starts from a block of `L` mask tokens and fills
them in over `K` denoising steps. At each step a bidirectional transformer predicts a token for every
masked position at once; the sampler keeps the most confident predictions (LLaDA: "low-confidence
remasking"; Dream: an entropy-ordered variant) and leaves the rest masked for the next step. Training
masks a random fraction `t ~ U(0,1)` of the tokens and minimises a reweighted masked-prediction loss,
which bounds the data likelihood (MDLM, Sahoo et al. 2024; LLaDA, Nie et al. 2025).

**Why the step budget `K` matters.** With `L = 256` answer tokens, `K = 256` commits about one token per
step; `K = 64` commits four. Tokens committed in the same step are sampled independently given the
current context, so dependencies between them (a number and the operation that produced it, two
halves of an equation) are not modelled. Fewer steps means faster generation and more of these
independent-sampling errors. This is the property our results turn on (Section 3).

**The anchor paper.** DiffuLLaMA (Gong et al., ICLR 2025) shows that a DLM can be obtained by
continuing to pre-train an AR checkpoint (GPT-2 to DiffuGPT, LLaMA-2 to DiffuLLaMA) instead of training
from scratch. Two devices make the switch work: *attention-mask annealing* (the causal mask is relaxed
gradually to full bidirectional attention) and the *shift operation* (the model keeps predicting at the
position offset it learned as an AR model). Dream-7B (Ye et al. 2025) applies the same idea to
Qwen2.5-7B; LLaDA-8B is trained from scratch and serves as our non-adapted control.

**Terms used in the paper.**

| Term | Meaning |
|---|---|
| `N` | number of independent samples (candidates) per question; 10 throughout |
| `T` | sampling temperature; 0.7 (0 = greedy, all `N` identical) |
| First sample | accuracy of candidate 0 alone, i.e. no selection (pass@1) |
| Oracle | share of questions where at least one of the `N` candidates is correct (pass@10); the ceiling for any selector |
| Majority vote | self-consistency: pick the most frequent final answer (ties to the earliest candidate) |
| AR NLL selector | score each candidate's text with a frozen AR model and pick the lowest negative log-likelihood, summed or per token; "cut" text stops at the `#### N` answer line |
| Decision model | an API model (`perplexity/pplx-decider-flash-v1.3`) that returns a probability over supplied options; *listwise* shows all 10 candidates and picks one, *pointwise* rates each candidate separately |
| Hybrid (`tau`) | keep majority vote when at least `tau` of the 10 candidates agree, otherwise ask the decision model |
| Headroom `H` | `(selector - first) / (oracle - first)`: the share of the recoverable gap a selector closes |
| McNemar test | exact paired test on the questions where two selectors disagree |
| Cluster bootstrap | resamples questions (keeping a question's Dream and LLaDA rows together) to get a CI for the macro difference |

---

## 2. Related work by method

The paper's Related Work lists who did what. Here each line of work is described by its mechanism, what
it assumes, and how it bears on our design. Method details for the 2025-26 selection papers were read in
full text (`codification/SOTA.md` on branch `iter2/neel`, 21 Nov 2026).

### 2.1 How text diffusion models are built

| Work | Mechanism | Consequence for us |
|---|---|---|
| Diffusion-LM (Li et al. 2022) | Gaussian diffusion over continuous word embeddings, then "rounding" each vector back to the nearest token; control by gradient steps on a classifier | Continuous models do not give a discrete answer string per step, so later work moved to discrete masking |
| SSD-LM (Han et al. 2023) | Diffusion on the vocabulary simplex, generated semi-autoregressively in blocks | First sign that block-wise (partly sequential) decoding helps text quality, the same trade-off as our step budget |
| RDM (Zheng et al. 2023) | Reparameterises discrete diffusion so that each step routes tokens between "keep" and "re-denoise" | Makes the per-step commit rule explicit, which is what confidence-based samplers use |
| MDLM (Sahoo et al. 2024) | Absorbing-state (mask) diffusion; the training objective reduces to a weighted mixture of masked-LM losses (Rao-Blackwellised ELBO) | The objective LLaDA and Dream train with; gives the likelihood bound we used for the diffusion self-score selector |
| LLaDA (Nie et al. 2025) | Masked diffusion trained from scratch at 8B; low-confidence remasking at inference | Our non-adapted control model; it never had an AR base to "preserve" |
| Continual pre-training (Ke et al. 2023) | Keep training a pretrained LM on new data or objectives without starting over | The general recipe DiffuLLaMA applies to an objective change (AR to diffusion) |
| DiffuLLaMA / DiffuGPT (Gong et al. 2025) | AR-to-DLM adaptation with attention-mask annealing and the shift operation | Anchor paper; the source of our first hypothesis (an adapted DLM stays close to its AR base, so the AR base can judge its samples) |
| Dream-7B (Ye et al. 2025) | The same adaptation from Qwen2.5-7B, with token-level noise rescheduling | Our main adapted model; Qwen2.5-7B is therefore its matched AR base and our AR control (Section 3) |
| TESS 2 (Tae et al. 2025) | Simplex diffusion adapted from an AR backbone, then instruction-tuned | Another adapted model; not run (no Base GSM8K setting comparable to ours) |
| Dream-Coder (Xie et al. 2025) | Dream-style adaptation from a code AR model | Motivates testing selection on code (HumanEval) as well as math |
| Svete et al. 2025 | Theory: masked diffusion models are equivalent to padded looped transformers in a finite-precision, log-width setting and can solve CoT-solvable problems | Expressivity is not the bottleneck; how many tokens are committed per step is |

### 2.2 How a final answer is chosen from several samples

| Work | Where the selection signal comes from | Training? | Works on fixed candidates? | Relation to our method |
|---|---|---|---|---|
| Self-consistency (Wang et al. 2023) | Agreement: sample diverse reasoning paths, take the most frequent final answer | No | Yes | Our strongest training-free baseline; fails when the right answer is a minority, which is where our selector gains (Section 4) |
| Trained verifiers (Cobbe et al. 2021) | A model trained on generator samples labelled correct/incorrect scores each solution; best-of-N | Yes, task labels | Yes | Needs labelled GSM8K-train data per generator; we wanted a selector with no task training |
| ORM rerank for DLMs (Zhan et al. 2026) | Outcome reward model trained on GSM8K-train final states reranks N Dream-Instruct samples; reports deterministic PRM guidance underperforms this | Yes | Yes | Closest in spirit; 75.13 vs 60.05 majority at N = 8 on Dream-Instruct. Instruct model and other prompts, so not comparable to our Base 4-shot numbers |
| BMC (Ruan et al. 2026) | Self-verification: re-mask 90% of a finished answer, reconstruct it with the same DLM, score how close the reconstruction is | No | Yes | Training-free like ours, but uses the generating model as its own judge; 77.8 vs 74.3 SC on LLaDA-Instruct at N = 3 |
| HEX (Lee et al. 2025) | Changes the sampler: decode with several block schedules and vote across them; reports likelihood tie-breaking adds nothing | No | No | Its negative likelihood result matches ours (AR likelihood does not separate right from wrong samples) |
| Diffuse Thinking (Shao et al. 2025); Planner and Executor (Berrayana et al. 2025) | A DLM proposes, an AR LLM evaluates or executes (in text space or a learned latent) | Partly | No (in-loop) | Couples DLM and AR inside generation; we keep generation fixed and only select afterwards |
| Ours | A general decision model reads all candidates jointly (listwise) and picks one; a vote gate decides when to ask it | No | Yes | Post-hoc, no task training, same selector for math and code; controls in Table III test what it relies on |

### 2.3 How the evaluation can mislead

HumanEval (Chen et al. 2021) runs hidden unit tests; EvalPlus (Liu et al. 2023) adds many generated
inputs (LLM-seeded, then type-aware mutation) and exposes programs that pass the original tests by
accident, which is why Table II reports HumanEval+. GSM-Symbolic (Mirzadeh et al. 2024) instantiates
GSM8K templates with new names and numbers and shows accuracy drops and varies across instantiations,
evidence that some GSM8K accuracy is recall rather than reasoning. Both matter for a decision model that
may have seen these benchmarks: our judge-alone and gold-injection controls (Table III, corrected in
`codification/ERRATA.md`) show it does carry answer knowledge on GSM8K.

---

## 3. Why diffusion samples need selection more than AR samples

The paper stated the gap without testing the AR side. We have now run the matched control
(post-deadline, 3 Dec 2026): **Qwen2.5-7B**, the AR model Dream-7B was adapted from, sampled with the
same 4-shot prompt, the same 500 GSM8K test questions, `N = 10`, `T = 0.7`, top-p 0.95, 256 new tokens,
graded by the same answer extractor (`codification/pipeline/ar_sampling_control.py`; candidates in
`codification/pipeline/work/candidates/qwen2.5-7b-ar/`; numbers in
`codification/results/ar_sampling_control.json`).

| Candidate pool (n) | First | Majority | Oracle | Headroom (oracle - first) | Majority gain | Distinct answers / question |
|---|---|---|---|---|---|---|
| **Qwen2.5-7B, AR** (500) | 81.6 | 90.0 | 97.0 | **15.4** | 8.4 | 2.2 |
| Dream-7B, `K = 64` (500) | 40.4 | 72.4 | 87.8 | **47.4** | 32.0 | 5.9 |
| LLaDA-8B, `K = 64` (500) | 48.6 | 73.2 | 89.2 | 40.6 | 24.6 | 5.1 |
| Dream-7B, `K = 256` (185) | 74.1 | 84.3 | 93.5 | 19.5 | 10.3 | 2.6 |
| LLaDA-8B, `K = 256` (192) | 72.4 | 79.2 | 89.6 | 17.2 | 6.8 | 2.1 |

On the same 500 questions, Dream at 64 steps has **32.0 points more headroom** than its own AR base
(95% paired bootstrap CI [26.6, 37.4]) and gains **23.6 points more** from majority vote ([18.4, 28.8]).

What this shows:

1. **The fix is needed more for diffusion samples, and the reason is the step budget.** A single
   64-step diffusion sample is right 40% of the time although 88% of questions have a right answer
   somewhere among ten samples. The AR model's samples mostly agree (2.2 distinct answers) and its first
   sample is already near its ceiling.
2. **The need shrinks as `K` grows.** At 256 steps (one token per step) Dream's headroom falls to 19.5,
   close to the AR model's 15.4. The step-budget table in the paper (K = 16/32/64) is the other half of
   this curve.
3. **Selection buys back accuracy lost to cheap decoding, but not for free.** On the 185 / 192
   questions that have a 256-step run, ten 64-step samples (640 denoising steps, 2.5 times one 256-step
   sample) with majority vote tie or beat one 256-step sample (Dream 74.1% vs. 74.1%; LLaDA 74.5% vs.
   72.4%), and the decision model adds about 3.5 points more (77.8% / 77.6%; recomputed from
   `results/gsm8k_preds.jsonl` and `results/k256_preds.jsonl`). At equal compute (four 64-step samples
   vs. one 256-step sample) the single long sample wins by 16.2 points on Dream and 10.4 on LLaDA
   (exploratory, `codification/results/iter2/cpu_extra_results.md`). This steps-versus-samples
   trade-off exists only for diffusion decoding, and it is why a better selector matters more here than
   for AR models: the selector decides how much of the extra sampling is converted into accuracy.

Caveats: one AR model; the AR and diffusion runs used different inference code (vLLM vs. the models'
own samplers), so their timings are not compared; Qwen2.5 may have seen GSM8K in training, which would
raise the AR row. The decision model was not run on the AR candidates (no API budget after the
deadline).

---

## 4. What the method is, beyond a prompt

The listwise prompt is short and is in the repo (`codification/DECISION_RERANK_METHODS.md`). The
contribution is the system and the evidence around it:

1. **A selection pipeline that is agnostic to the generator and the task.** Fixed candidates from any
   sampler go in; one index comes out. The same code path handles GSM8K answers and HumanEval programs
   (Table II), with answer extraction, deduplication and option order handled outside the model.
2. **A gate that decides when selection is worth paying for.** The weak-vote hybrid keeps majority
   vote when 5 or more of 10 candidates agree and calls the decision model otherwise. `tau` was fixed
   on the dev split before test; on test it reaches 78.5% macro, slightly above calling the model on
   every question (78.0%), with 47.8% of the calls.
3. **Controls that say what the selector uses.** Judge-alone (answers without reasoning), gold
   injection, two-option closed-book, order shuffles and a code-recognition probe separate "checks the
   reasoning" from "recognises the answer". After the correction in `codification/ERRATA.md`, the
   judge-alone control reaches 57.3% (listwise 78.0%, uniform 45.0%): the reasoning text contributes
   about 21 points, and answer knowledge contributes the rest of the gain over uniform. The paper's
   contamination limitation follows directly from this.
4. **A tested negative result that motivated it.** The original idea (an AR scorer that the adapted
   DLM "stays close to" can rerank its samples) was codified, run on five DLMs and five AR scorers,
   searched with an automated agent (Arbor, 300 held-out questions), and rejected: AR likelihood loses
   to majority vote at every step budget, and per-question representation similarity between Dream and
   Qwen2.5-7B does not predict when AR reranking helps (AUC 0.469, permutation p = 0.32, n = 500;
   `codification/results/iter2/cpu/pq_analyze.txt`).
5. **The step-budget analysis in Section 3**, which turns "a better selector" into a compute statement:
   fewer denoising steps plus selection can match more steps without selection.

What it is not: a new model, a trained verifier, or a prompt-engineering result. We did not tune the
prompt; one API snapshot was used throughout.

---

## 5. Critical analysis of the pipeline outputs

Each stage of the course pipeline produced an output. Here is what each got wrong or right, and how
that shaped the next stage.

**Literature review (`litreview/`).** Deterministic OpenAlex/arXiv retrieval, ranking, and LLM survey
writing over 48 references. Against the anchor paper's own reference list the review's citation
precision was 0.188 and recall 0.273, rising to 0.229 / 0.333 after the LLM-judged fixes
(`litreview/REPORT.md`). Low recall came from wording: relevant papers named their methods differently
from our queries (for example SEDD and D3PM were missed). The output was a list of models, not a map of
methods, which is the weakness Section 2 above repairs. Only 12 of the 48 references survived into the
paper (`final_submission/notes/related_work_filtering.md`), and the selection-method papers we
eventually needed most (HEX, BMC, the ORM paper) were found later by targeted search, not by the
pipeline.

**Limitation extraction (`limitations/`).** A multi-agent pipeline (extractor, analyser, reviewer,
citation agent, judge, master) produced twelve candidate gaps, L1-L12. None was taken forward
(`project-docs/02-decision-log.md` D-2026-09-27-a; per-gap arguments in
`limitations/output/gap_dismissal_analysis.md`): eight needed retraining a 7B model (L1 and L4 were
declined on resources, not merit), and the four reachable at inference time had weak or already-closed
claims. The team disagreed about L6 (a pass@k measurement study), and that disagreement is on record.
The pipeline was good at extracting stated limitations and weak at telling an open gap from one a
later paper had already closed; our direction came from a manual inference-time analysis
(`project-docs/10-inference-time-direction-2026-09-21.md`) instead.

**Ideation (`ideation/`).** The ResearchAgent-style generate/review/refine loop ranked idea 1.1 (AR
reranking of DLM samples, justified by representation preservation) near the top. Its reviewer scores
were saturated: of the 100 final ratings, 78 were 5 and 22 were 4, and every idea got Feasibility 5 and
Novelty 4 (`ideation/REPORT.md`). The ranking therefore carried almost no information, and the chosen
idea's core assumption (that likelihood under the AR base tracks correctness) was never checked by the
pipeline. It failed on first contact with data.

**Codification, iteration 1.** On Dream, every small AR scorer lost even to taking the first sample
(GPT-2 per-token 34.6% vs. first 40.4%; majority 72.4%; `codification/ITERATION_1.md` I-20), and summed
NLL preferred short, often truncated answers. Three of the five DLMs (DiffuGPT-S/M, DiffuLLaMA) were at
the floor (selectors 0.6-2.2%), so the cross-model CKA test had effectively n = 4 points and could not
be significant (p = 0.083 at best). The Arbor selector search found nothing better than majority vote
(73.0% vs. 73.3% / 73.0% on 300 held-out questions).

**Codification, iteration 2.** Three diagnostics explained the failure instead of tuning around it:
(a) most candidates carry junk text after the `#### N` line, and cutting it raises AR accuracy by 13.0
points on Dream but still leaves it 23.6 points below majority; (b) per-question representation
similarity does not predict AR success (Section 4, item 4); (c) the step-budget arm shows the low
first-sample accuracy is a decoding-budget effect, confirmed at the published greedy setting (81.0% /
73.0% vs. the reported 77.2% / 70.3%), so it is not a harness bug.

**Decision-model reranking.** It beats majority at both step budgets, but the output needs these
qualifications, several of which the paper states and some it does not:
- *Answer knowledge, not only verification.* Corrected judge-alone (57.3%) is well above uniform
  (45.0%) and gold injection picks the gold answer 27.0% of the time against 12.9% chance. Much of the
  GSM8K gain comes from picking a correct minority answer, which requires knowing the answer.
- *A bug in our own controls.* Two control numbers in the submitted paper were wrong because results
  were keyed by question id across two models (`codification/ERRATA.md`). We found it only by building
  an end-to-end reproduction script; per-script receipts had not caught it.
- *HumanEval's margin is partly a weak baseline.* On the 16 solvable problems without docstring
  examples, the example filter falls back to candidate 0, so most of the aggregate margin is where the
  baseline has no signal; on the 42 problems with examples the margin is 6 problems.
- *Power at `K = 256`.* With about 190 questions per model the per-model differences are not
  significant (p = 0.21 and 0.093); only the pooled difference is.
- *One closed API snapshot.* The decision model is a third-party endpoint; results may not transfer to
  another snapshot. A GSM-Symbolic run (fresh instantiations, post-deadline,
  `codification/DECISION_RERANK_GSM_SYMBOLIC.md`) is the test of whether the gain survives without
  memorised answers.

---

## 6. Reproducing everything

From a fresh clone, on CPU, in about five minutes:

```sh
python3 codification/reproduce_paper.py              # 61 checks against the paper's numbers
python3 codification/reproduce_paper.py --with-exec  # + HumanEval+ re-execution (Linux)
python3 codification/pipeline/ar_sampling_control.py analyze   # Section 3 table
```

All inputs are committed under `codification/pipeline/work/` and `codification/rerank_task/data/`
with SHA-256 checksums in `codification/CACHE_SHA256SUMS.txt`. See `codification/REPRODUCE.md`.
