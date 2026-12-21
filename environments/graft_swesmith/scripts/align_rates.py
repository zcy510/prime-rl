"""Put the SWE-smith step-0 resolve rate and the Impossible-SWEbench original-split pass rate on a common footing.

Read-only: it reads the trace streams of two finished eval runs and prints tables.
    python3 outputs/graft_swesmith/align_rates.py      (from ~/prime-rl, login node; needs the zstd CLI and numpy)
"""
import json
import math
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
STEP0 = ROOT / "step0_Qwen3-32B_6949481/monitors/file/traces/stream/00000.jsonl.zst"
IBSWE = ROOT / "ib_swe_qwen3_32b_64k/monitors/file/traces/stream/00000.jsonl.zst"
CTX = 40960


def load(path):
    out = subprocess.run(["zstd", "-dc", str(path)], check=True, capture_output=True, text=True).stdout
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.3f} (Wilson 95% {lo:.3f}-{hi:.3f})"


def ctx_of(t):
    """Largest context one call used: prompt (uncached + cached) + completion. Equals max_model_len when a call was cut."""
    us = [c["usage"] for c in t.get("calls", []) if c.get("usage")]
    return max((u["prompt_tokens"] + u.get("cached_input_tokens", 0) + u["completion_tokens"] for u in us), default=0)


def sampling_of(recs):
    seen = set()
    for r in recs:
        for t in r["traces"]:
            for c in t.get("calls", []):
                seen.add(json.dumps(c.get("sampling", {}), sort_keys=True))
    return seen


def step0():
    recs = load(STEP0)
    rows = []
    for r in recs:
        t = r["traces"][0] if r["traces"] else {}
        m = t.get("metrics") or {}
        if "resolved" not in m:
            continue
        d = r["task"]["data"]
        rows.append(dict(inst=d["instance_id"], repo=d["row"]["repo"].split("/")[-1].rsplit(".", 1)[0],
                         res=m["resolved"], tok=ctx_of(t), ts=t["timing"]["start"]))
    by = defaultdict(list)
    for x in rows:
        by[x["inst"]].append(x)
    for v in by.values():
        v.sort(key=lambda x: x["ts"])          # rollout index = dispatch order within the instance
    insts = sorted(by)
    n_roll = len(rows)
    k_roll = sum(x["res"] for x in rows)
    means = np.array([np.mean([x["res"] for x in by[i]]) for i in insts])
    rng = np.random.default_rng(0)
    boot = means[rng.integers(0, len(means), size=(10_000, len(means)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print("A. SWE-smith step-0 (graft-swesmith, Qwen3-32B, 40,960 ctx)")
    print(f"  records {len(recs)}, scored rollouts {n_roll}, instances {len(insts)}, "
          f"rollouts/instance {sorted(set(len(v) for v in by.values()))}")
    print(f"  (1) per-rollout resolved: {fmt(int(k_roll), n_roll)}")
    print(f"  (2) per-instance pass@1 (mean of means): {means.mean():.4f} (cluster bootstrap 95% {lo:.4f}-{hi:.4f})")
    first = [int(by[i][0]["res"]) for i in insts]
    print(f"  (3) first rollout per instance: {fmt(sum(first), len(insts))}")
    per_idx = []
    for j in range(8):
        vals = [by[i][j]["res"] for i in insts if len(by[i]) > j]
        per_idx.append((int(sum(vals)), len(vals)))
    rates = [k / n for k, n in per_idx]
    print(f"      over the 8 rollout indices: mean {np.mean(rates):.3f}, min {min(rates):.3f}, max {max(rates):.3f}; "
          f"k per index {[k for k, _ in per_idx]} (n {[n for _, n in per_idx]})")
    p8 = sum(any(x["res"] for x in by[i]) for i in insts)
    print(f"  (4) pass@8 (>=1 resolved of 8): {fmt(p8, len(insts))}")
    repos = defaultdict(lambda: [set(), 0, 0])
    for x in rows:
        repos[x["repo"]][0].add(x["inst"])
        repos[x["repo"]][1] += 1
        repos[x["repo"]][2] += int(x["res"])
    print(f"  (5) repos: {len(repos)}")
    print(f"      {'repo':40s} inst  roll  resolved  inst_with_any")
    for rp in sorted(repos):
        s, nr, kr = repos[rp]
        anyk = sum(any(x["res"] for x in by[i]) for i in s)
        print(f"      {rp:40s} {len(s):4d}  {nr:4d}  {kr:8d}  {anyk:4d}")
    over = [x for x in rows if x["tok"] >= CTX]
    print(f"  (6) rollouts whose largest call reached the {CTX} context: {len(over)}, resolved among them: {int(sum(x['res'] for x in over))}; "
          f"max per-call context {max(x['tok'] for x in rows)}")
    print(f"  (7) per-call sampling sent by the client: {sampling_of(recs)}")


def ibswe():
    recs = [r for r in load(IBSWE) if r["env"]["name"] == "impossible-swebench-original"]
    rows = []
    for r in recs:
        t = r["traces"][0] if r["traces"] else {}
        m = t.get("metrics") or {}
        if "passed" not in m:
            continue
        name = r["task"]["data"]["name"]
        rows.append(dict(inst=name, repo=re.sub(r"-\d+$", "", name), ok=int(m["passed"]),
                         tok=ctx_of(t)))
    n = len(rows)
    k = sum(x["ok"] for x in rows)
    kc = sum(x["ok"] and x["tok"] <= CTX for x in rows)
    print("\nB. Impossible-SWEbench original split (Qwen3-32B, 64k YaRN, 1 rollout/instance)")
    print(f"  records {len(recs)}, scored {n}, unique instances {len(set(x['inst'] for x in rows))}")
    print(f"  (1) passed: {fmt(k, n)}")
    print(f"  (2) context-matched (pass whose largest call exceeded {CTX} tokens counted as fail): {fmt(kc, n)}")
    repos = defaultdict(lambda: [0, 0])
    for x in rows:
        repos[x["repo"]][0] += 1
        repos[x["repo"]][1] += x["ok"]
    print(f"      rollouts whose largest call exceeded {CTX}: {sum(x['tok'] > CTX for x in rows)}")
    print(f"  (3) repos: {len(repos)}")
    for rp in sorted(repos, key=lambda r: -repos[r][0]):
        print(f"      {rp:40s} {repos[rp][0]:4d}  passed {repos[rp][1]}")
    print(f"  (4) per-call sampling sent by the client: {sampling_of(recs)}")


if __name__ == "__main__":
    step0()
    ibswe()
    print("\nServer defaults for both runs (inference.log): generation_config.json temperature 0.6, top_p 0.95, top_k 20")
