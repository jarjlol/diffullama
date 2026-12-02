"""AR-sampling control: do autoregressive samples need reranking as much as diffusion samples?

    python3 ar_sampling_control.py generate --model Qwen/Qwen2.5-7B --tag qwen2.5-7b-ar   # GPU, vLLM
    python3 ar_sampling_control.py analyze                                                  # CPU

Added 3 Dec 2026 (post-submission). Dream-v0-Base-7B was adapted from Qwen2.5-7B, so this is
a matched pair: same weights family, same 4-shot prompt (common.build_prompt, the shots in
work/data/shots.json), same 500 test questions as work/candidates/dream-base/test.jsonl,
N = 10 samples, temperature 0.7, top-p 0.95 (Dream's settings), 256 new tokens, seed 0.
Answers are extracted and graded with the protected rerank_task/task.py, exactly as for the
diffusion candidates. Output rows use the generate_candidates.py format, so decision_eval.py
and the other CPU scripts read them unchanged:
work/candidates/<tag>/test.jsonl.

`analyze` prints, for each candidate pool, first-sample accuracy, majority vote, oracle
(any of 10 correct), the selection headroom (oracle - first) and the share of that headroom
majority vote closes, with a paired bootstrap CI for Dream-vs-AR differences on the same
questions.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time

from common import TASK, WORK, build_prompt, read_jsonl

sys.path.insert(0, str(TASK))
import task  # noqa: E402


def generate(a) -> int:
    from vllm import LLM, SamplingParams
    shots = json.loads((WORK / "data" / "shots.json").read_text(encoding="utf-8"))[:4]
    uids = [r["uid"] for r in read_jsonl(WORK / "candidates" / "dream-base" / "test.jsonl")]
    qs = {q["uid"]: q for q in read_jsonl(WORK / "data" / "test.jsonl")}
    prompts = [build_prompt(qs[u]["question"], shots) for u in uids]
    llm = LLM(model=a.model, seed=0, gpu_memory_utilization=0.85, max_model_len=4096)
    sp = SamplingParams(n=10, temperature=0.7, top_p=0.95, max_tokens=256, seed=0)
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    sec = (time.time() - t0) / len(prompts)
    dest = WORK / "candidates" / a.tag / "test.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        for u, p, o in zip(uids, prompts, outs):
            texts = [c.text for c in o.outputs]
            f.write(json.dumps({"uid": u, "model": a.tag, "question": qs[u]["question"], "prompt": p,
                                "hf": a.model, "sampler": "vllm T=0.7 top_p=0.95 n=10 max_tokens=256 seed=0",
                                "gen_seconds": round(sec, 3),
                                "candidates": [{"text": t, "answer": task.extract_answer(t)} for t in texts]},
                               ensure_ascii=False) + "\n")
    print(f"wrote {len(uids)} rows -> {dest}  ({sec:.2f} s/question, batched)")
    return 0


def majority(answers):
    counts = collections.Counter(x for x in answers if x is not None)
    if not counts:
        return 0
    best = max(counts.values())
    return next(i for i, x in enumerate(answers) if x is not None and counts[x] == best)


def per_item(tag: str, gold: dict) -> dict:
    out = {}
    for r in read_jsonl(WORK / "candidates" / tag / "test.jsonl"):
        ans = [c.get("answer") for c in r["candidates"]]
        ok = [bool(x is not None and task.is_correct(x, gold[r["uid"]])) for x in ans]
        out[r["uid"]] = {"first": ok[0], "majority": ok[majority(ans)], "oracle": any(ok),
                         "distinct": len({x for x in ans if x is not None})}
    return out


def analyze(a) -> int:
    gold = {r["uid"]: r["answer"] for r in read_jsonl(TASK / "data" / "test" / "gold.jsonl")}
    pools = a.pools or ["qwen2.5-7b-ar", "dream-base", "llada-base", "dream-base@k256", "llada-base@k256"]
    res = {}
    print(f"{'pool':18s} {'n':>4s} {'first':>6s} {'major':>6s} {'oracle':>6s} {'o-f':>6s} {'m-f':>6s} {'closed':>7s} {'distinct':>8s}")
    for p in pools:
        if not (WORK / "candidates" / p / "test.jsonl").exists():
            continue
        it = per_item(p, gold)
        n = len(it)
        f, m, o = (sum(v[k] for v in it.values()) / n for k in ("first", "majority", "oracle"))
        d = sum(v["distinct"] for v in it.values()) / n
        res[p] = {"n": n, "first": f, "majority": m, "oracle": o, "headroom": o - f,
                  "majority_gain": m - f, "share_closed": (m - f) / (o - f) if o > f else None,
                  "mean_distinct_answers": d}
        print(f"{p:18s} {n:4d} {f:6.3f} {m:6.3f} {o:6.3f} {o - f:+6.3f} {m - f:+6.3f} "
              f"{((m - f) / (o - f) if o > f else float('nan')):7.2f} {d:8.2f}")
    # Paired comparison on the same questions: headroom (oracle - first) and majority gain.
    if "qwen2.5-7b-ar" in res and "dream-base" in res:
        ar, dr = per_item("qwen2.5-7b-ar", gold), per_item("dream-base", gold)
        common = sorted(set(ar) & set(dr))
        rng = random.Random(0)
        def stat(us, key):
            g = lambda t, u: (t[u]["oracle"] - t[u]["first"]) if key == "headroom" else (t[u]["majority"] - t[u]["first"])
            return sum(g(dr, u) - g(ar, u) for u in us) / len(us)
        for key in ("headroom", "majority_gain"):
            obs = stat(common, key)
            boots = sorted(stat([rng.choice(common) for _ in common], key) for _ in range(10_000))
            res[f"dream_minus_ar_{key}"] = {"delta": obs, "ci95": [boots[249], boots[9749]], "n": len(common)}
            print(f"Dream(K=64) minus AR, {key:13s}: {obs:+.3f}  95% CI [{boots[249]:+.3f}, {boots[9749]:+.3f}]  n={len(common)}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        print("wrote", a.json)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--model", default="Qwen/Qwen2.5-7B")
    g.add_argument("--tag", default="qwen2.5-7b-ar")
    z = sub.add_parser("analyze")
    z.add_argument("--pools", nargs="*", default=None)
    z.add_argument("--json", default=None)
    a = ap.parse_args()
    return generate(a) if a.cmd == "generate" else analyze(a)


if __name__ == "__main__":
    raise SystemExit(main())
