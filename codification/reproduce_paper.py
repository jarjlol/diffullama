"""Recompute the paper's numbers from the committed caches, on CPU, in one command.

    python3 codification/reproduce_paper.py            # all CPU checks (about 5 minutes)
    python3 codification/reproduce_paper.py --with-exec # also re-run HumanEval+ tests
                                                        # (executes model-written code in
                                                        #  subprocesses; Linux, needs numpy)

No GPU, no model weights and no API key are needed. Every input is committed under
codification/pipeline/work/ and codification/rerank_task/data/ and listed with its SHA-256
in codification/CACHE_SHA256SUMS.txt. The scripts run on a temporary copy of
codification/, so committed results are never overwritten.

What this does NOT redo: candidate generation and AR/diffusion scoring (GPU, see
codification/README.md section B) and the decision-model API calls (their raw responses are
the committed work/openrouter/*.results.jsonl files). The K = 256 decision-model rows are
recomputed from the committed per-item predictions (results/k256_preds.jsonl) because the raw
K = 256 API responses were scored on another member's machine.

Exit status 0 means every checked number matches the value printed in the paper (or, for the
two corrected controls, the corrected value in codification/ERRATA.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent          # codification/
TOL = 0.0006                                     # paper rounds to 0.1 points

rows: list[tuple[str, str, float, float, bool]] = []


def check(section: str, name: str, got: float, want: float, tol: float = TOL) -> None:
    rows.append((section, name, got, want, abs(got - want) <= tol))


def verify_manifest() -> int:
    bad = 0
    lines = (HERE / "CACHE_SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for line in lines:
        if not line.strip():
            continue
        digest, rel = line.split(maxsplit=1)
        p = HERE / rel.strip()
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            print("  SHA-256 mismatch or missing:", rel)
            bad += 1
    print(f"cache manifest: {len(lines) - bad}/{len(lines)} files match")
    return bad


def run(pipe: Path, *args: str) -> str:
    cmd = [sys.executable, *args]
    p = subprocess.run(cmd, cwd=pipe, capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if p.returncode != 0:
        print(p.stdout[-2000:], p.stderr[-2000:])
        raise SystemExit(f"failed: {' '.join(args)}")
    return p.stdout


def last_int_pair(text: str, prefix: str) -> tuple[int, int]:
    line = next(l for l in text.splitlines() if l.startswith(prefix))
    a, b = line.split(":", 1)[1].split("=")[0].replace("picked gold", "").strip().split("/")
    return int(a), int(b)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-exec", action="store_true")
    ap.add_argument("--keep", default=None, help="keep the temporary copy and logs here")
    a = ap.parse_args()

    if verify_manifest():
        return 1
    tmp = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="repro_"))
    root = tmp / "codification"
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(HERE, root, ignore=shutil.ignore_patterns("__pycache__", "*.pt"))
    pipe, res = root / "pipeline", root / "results"
    print("working copy:", root)

    # Table I, K = 64 (500 questions per model)
    print("[1/7] GSM8K selectors, K=64 ...")
    run(pipe, "decision_eval.py", "--split", "test", "--models", "dream-base", "llada-base",
        "--json", str(tmp / "gsm8k.json"))
    t = json.loads((tmp / "gsm8k.json").read_text(encoding="utf-8"))["table"]
    paper = {  # selector: (Dream, LLaDA) as printed in Table I
        "first": (40.4, 48.6), "random(exp.)": (41.2, 48.8),
        "ar.qwen7b-cut.mean": (27.6, 48.2), "ar.qwen7b-cut.sum": (48.8, 52.2),
        "qwen.choice": (52.4, 60.4), "majority": (72.4, 73.2),
        "decision.pointwise": (74.2, 80.8), "decision.listwise": (77.0, 79.0),
        "oracle": (87.8, 89.2)}
    for sel, (d, l) in paper.items():
        check("Table I K=64", f"{sel} Dream", t["dream-base"][sel], d / 100)
        check("Table I K=64", f"{sel} LLaDA", t["llada-base"][sel], l / 100)

    print("[2/7] weak-vote hybrid (tau fixed on dev) ...")
    run(pipe, "weak_vote_threshold.py", "--split", "test", "--models", "dream-base", "llada-base")
    run(pipe, "weak_vote_threshold.py", "--table", "--out", str(tmp / "wv.json"))
    wv = json.loads((tmp / "wv.json").read_text(encoding="utf-8"))
    check("Table I hybrid", "tau selected on dev", wv["selected_on_dev"], 5, 0)
    tm = wv["test"]["models"]
    check("Table I hybrid", "Dream", tm["dream-base"]["T5"]["accuracy"], 0.780)
    check("Table I hybrid", "LLaDA", tm["llada-base"]["T5"]["accuracy"], 0.790)
    calls = (tm["dream-base"]["T5"]["judge_fraction"] + tm["llada-base"]["T5"]["judge_fraction"]) / 2
    check("Table I hybrid", "judge-call fraction", calls, 0.478)

    print("[3/7] GSM8K selectors, K=256 (from per-item predictions) ...")
    k = [json.loads(l) for l in (res / "k256_preds.jsonl").read_text(encoding="utf-8").splitlines() if l]
    want256 = {"first": (74.1, 72.4), "ar.qwen7b-cut.mean": (73.5, 75.0),
               "ar.qwen7b-cut.sum": (75.7, 76.6), "majority": (84.3, 79.2),
               "decision.listwise": (87.6, 83.9), "oracle": (93.5, 89.6)}
    for sel, (d, l) in want256.items():
        for model, w in (("dream-base@k256", d), ("llada-base@k256", l)):
            rr = [r for r in k if r["model"] == model]
            acc = sum(r["oracle"] if sel == "oracle" else r["correct"][sel] for r in rr) / len(rr)
            check("Table I K=256", f"{sel} {model.split('-')[0]} (n={len(rr)})", acc, w / 100)

    print("[4/7] step budget K=16/32/64 ...")
    out = run(pipe, "step_arm.py")
    blocks = out.split("== ")
    for b, want in ((blocks[1], {16: (0.026, 0.032), 32: (0.124, 0.234), 64: (0.404, 0.724)}),
                    (blocks[2], {16: (0.036, 0.032), 32: (0.228, 0.510), 64: (0.486, 0.732)})):
        name = b.split()[0]
        for line in b.splitlines():
            f = line.split()
            if len(f) > 3 and f[0] in ("16", "32", "64"):
                check("step budget", f"{name} K={f[0]} first", float(f[1]), want[int(f[0])][0])
                check("step budget", f"{name} K={f[0]} majority", float(f[2]), want[int(f[0])][1])

    print("[5/7] HumanEval (Table II, standard tests) ...")
    run(pipe, "humaneval_eval.py", "--models", "dream-base", "--json", str(tmp / "he.json"))
    he = json.loads((tmp / "he.json").read_text(encoding="utf-8"))["table"]["dream-base"]
    for sel, w in {"decision.listwise": 40.3, "decision.pointwise": 38.2, "example-filter": 27.8,
                   "first": 10.4, "mbr-exec": 6.2, "ar.qwen7b.mean": 4.9, "ar.qwen7b.sum": 5.6,
                   "random(exp.)": 8.5, "oracle": 40.3}.items():
        check("Table II HE", sel, he[sel], w / 100)
    if a.with_exec:
        print("      HumanEval+ re-execution ...")
        run(pipe, "humaneval_plus_eval.py", "--out", str(tmp / "heplus.json"))
        hp = json.loads((tmp / "heplus.json").read_text(encoding="utf-8"))
        check("Table II HE+", "n items", hp["n_items"], 142, 0)
        check("Table II HE+", "listwise", hp["plus"]["decision.listwise"], 0.359)
        check("Table II HE+", "oracle", hp["plus"]["oracle"], 0.373)

    print("[6/7] controls (Table III) ...")
    o = run(pipe, "judge_controls.py", "--eval", "--mode", "judge",
            "--results", "work/openrouter/gsm8k.judge.results.jsonl",
            "--prompts", "work/openrouter/gsm8k.judge.prompts.jsonl")
    ok, n = last_int_pair(o, "judge-alone")
    # 43 of 1,000 items have one distinct answer and are not sent to the model (42 correct).
    check("Table III", "judge-alone (CORRECTED, see ERRATA.md)", (ok + 42) / (n + 43), 0.573)
    o = run(pipe, "judge_controls.py", "--eval", "--mode", "gold",
            "--results", "work/openrouter/gsm8k.gold.results.jsonl",
            "--prompts", "work/openrouter/gsm8k.gold.prompts.jsonl")
    ok, n = last_int_pair(o, "gold injection")
    check("Table III", "gold injection (CORRECTED, see ERRATA.md)", ok / n, 31 / 115)
    o = run(pipe, "gsm8k_shuffle.py", "--eval", "--plain", "work/openrouter/dev.gsm8k.plain.results.jsonl",
            "--shuf", "work/openrouter/dev.gsm8k.shuf.results.jsonl")
    line = next(l for l in o.splitlines() if l.startswith("plain"))
    check("Table III", "order shuffle, plain", float(line.split()[1]), 0.745)
    check("Table III", "order shuffle, shuffled", float(line.split()[4]), 0.745)
    meta = [json.loads(l) for l in (pipe / "work/openrouter/test.closedbook.meta.jsonl").read_text(encoding="utf-8").splitlines() if l]
    cb = {r["uid"]: r for r in map(json.loads, (pipe / "work/openrouter/test.closedbook.results.jsonl").read_text(encoding="utf-8").splitlines()) if r}
    hit = sum(max(cb[m["uid"]]["probs"], key=cb[m["uid"]]["probs"].get) == m["gold_letter"] for m in meta)
    check("Table III", "2-option closed-book", hit / len(meta), 0.925)
    if os.name == "nt":  # the script imports `resource`, which Windows lacks
        print("      (Windows: HE recognition read from the committed result, not recomputed)")
    else:
        run(pipe, "humaneval_recognition.py", "--eval")
    rec = json.loads((res / "humaneval_recognition_result.json").read_text(encoding="utf-8"))
    tot = sum(s["correct"] for s in rec["splits"].values()) / sum(s["n"] for s in rec["splits"].values())
    check("Table III", "HE recognition", tot, 59 / 60)

    print("[7/7] done\n")
    width = max(len(r[1]) for r in rows)
    fails = 0
    for sec, name, got, want, ok in rows:
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {sec:15s} {name:{width}s} got {got:8.4f}  paper {want:8.4f}")
    print(f"\n{len(rows) - fails}/{len(rows)} numbers match")
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
