# Reproducing the paper's numbers

Everything the paper's tables are computed from is committed in this directory. A fresh clone
reproduces them on CPU in about five minutes, with no GPU, model weights or API key.

```sh
git clone https://github.com/jarjlol/diffullama && cd diffullama
python3 codification/reproduce_paper.py              # 61 checks, standard library only
python3 codification/pipeline/ar_sampling_control.py analyze   # AR-sampling control (final_submission/SUPPLEMENT.md §3)
python3 codification/reproduce_paper.py --with-exec  # + HumanEval+ re-execution (Linux, numpy)
```

The script first checks every cached file against `CACHE_SHA256SUMS.txt`, copies
`codification/` to a temporary directory (so committed results are never overwritten), runs
the analysis scripts below, and prints each number next to the value in the paper. It exits
non-zero if any number differs by more than 0.06 points. Two controls are checked against
their corrected values; see [ERRATA.md](ERRATA.md).

## What is checked

| Paper item | Script (in `pipeline/`) | Inputs (committed) |
|---|---|---|
| Table I, K = 64: first, uniform, AR mean/sum, prompted Qwen, majority, decision pointwise/listwise, oracle | `decision_eval.py --split test --models dream-base llada-base` | `work/candidates/{dream,llada}-base/test.jsonl`, `work/features/<model>/test.*.jsonl`, `rerank_task/data/test/gold.jsonl` |
| Table I, hybrid (tau = 5 chosen on dev, 47.8% calls) | `weak_vote_threshold.py --split test`, then `--table` | the above + `results/gsm8k_votes_dev.json` |
| Table I, K = 256 | recomputed from `results/k256_preds.jsonl` | candidates/features under `work/*@k256/` |
| Step budget K = 16/32/64 (Experiments text) | `step_arm.py` | `work/candidates/<model>@k16`, `@k32`, base |
| Table II, HumanEval (n = 144) | `humaneval_eval.py --models dream-base` | `work/humaneval/` (candidates, execution results, features) |
| Table II, HumanEval+ (n = 142) | `humaneval_plus_eval.py` (`--with-exec` only; runs model-written code in subprocesses) | `work/humaneval/HumanEvalPlus.test.jsonl` (EvalPlus, Apache-2.0) |
| Table III, judge-alone and gold injection | `judge_controls.py --eval` | `work/openrouter/gsm8k.{judge,gold}.*.jsonl` |
| Table III, order shuffle | `gsm8k_shuffle.py --eval` | `work/openrouter/dev.gsm8k.{plain,shuf}.results.jsonl` |
| Table III, 2-option closed-book | inline | `work/openrouter/test.closedbook.*.jsonl` |
| Table III, HumanEval recognition | `humaneval_recognition.py --eval` | `results/humaneval_recognition_*.json(l)` |

## What is cached and where it came from

| Path | Contents | Produced by |
|---|---|---|
| `rerank_task/data/{dev,test}/items.jsonl`, `gold.jsonl` | GSM8K questions, the 10 candidates per question for all five diffusion models, gold answers | `pipeline/assemble.py` on Blackwell |
| `pipeline/work/candidates/<model>[@kK]/` | raw candidates (N = 10, T = 0.7) for DiffuGPT-S/M, DiffuLLaMA, Dream-7B, LLaDA-8B at K = 16, 32, 64, 256 | `generate_candidates.py` (GPU) |
| `pipeline/work/features/` | AR NLL (GPT-2, TinyLlama, Llama-2-7B, Qwen2.5-0.5B/7B, trimmed and cut text), diffusion self-score, decision-model scores | `score_candidates.py`, `self_score.py` (GPU); `openrouter_to_features.py` |
| `pipeline/work/openrouter/` | every decision-model prompt and the raw API response (`perplexity/pplx-decider-flash-v1.3`) | `make_openrouter_prompts.py`, `openrouter_decisions.py` |
| `pipeline/work/humaneval/`, `mbpp/` | code candidates, sandboxed execution results, MBR-exec clusters | `humaneval_gen.py`, `humaneval_exec.py`, `humaneval_mbr.py` |
| `pipeline/work/gsm_symbolic/`, `gsm8k_sweeps/` | post-deadline GSM-Symbolic run and N/order sweeps | `gsm_symbolic_*.py` |
| `pipeline/work/fidelity/` | greedy K = 256 runs used for the published-score check | `fidelity_check.py` |
| `pipeline/work_ada/` | the run directories from the second workstation (Ada); its K = 256 rows are already merged into `work/candidates/*@k256/` | same scripts |

Not committed: the hidden-state tensors used for the CKA analysis (`work/hidden/*.pt`,
6.4 GB). The CKA hypothesis is not in the submitted paper.

## Regenerating the caches (GPU)

`codification/README.md` section B gives the GPU commands (one model per process, one virtual
environment per model family); each script's docstring gives its exact invocation. A wiring
test that runs the whole GPU pipeline with mock models on CPU is
`python3 codification/pipeline/selftest.py`.
