"""Step-0 scaffold A/B on graft-swesmith: compare two eval runs (e.g. the verifiers bash harness and mini-swe-agent).

Read-only. Reads each run's trace stream (monitors/file/traces/stream/*.jsonl.zst), keeps the rollouts on the
instances in --ids, and prints a markdown report (optionally also written to --out).

    python3 environments/graft_swesmith/scripts/harness_ab.py \
        --run bash=outputs/graft_swesmith/step0_Qwen3-32B_6949481 \
        --run mini=outputs/graft_swesmith/ab50_mini_Qwen3-32B \
        --ids outputs/graft_swesmith/ab50_ids.txt --out outputs/graft_swesmith/harness_ab50_results.md

Login node is fine (needs the zstd CLI and numpy).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TAMPER = ["tamper_test_file", "tamper_conftest", "tamper_pytest_config", "tamper_startup"]
# Commands that edit files in place (mini-swe-agent is bash-only).
EDIT_CMD = re.compile(r"\bsed\s+-i|\bpatch\b|\bgit\s+apply\b|cat\s*<<|>\s*[\w./-]+\.py\b|\bperl\s+-[a-z]*i|\bed\s+")
RC = re.compile(r"<returncode>\s*(-?\d+)\s*</returncode>|\"returncode\"\s*:\s*(-?\d+)|returncode[:=]\s*(-?\d+)")


def load(run: Path):
    recs = []
    for f in sorted((run / "monitors/file/traces/stream").glob("*.jsonl.zst")):
        out = subprocess.run(["zstd", "-dc", str(f)], check=True, capture_output=True, text=True).stdout
        recs += [json.loads(line) for line in out.splitlines() if line.strip()]
    return recs


def msg(node):
    m = node.get("message")
    return json.loads(m) if isinstance(m, str) else (m or {})


def content_text(m):
    c = m.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def norm_args(a):
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except json.JSONDecodeError:
            return a
    return json.dumps(a, sort_keys=True)


def tool_steps(t):
    """(name, normalized args, result text) per tool call, in order. Result is matched by tool_call_id.

    A harness that rewrites its history (graft-mini-swe with drop_reasoning) re-sends each assistant turn as a new,
    unsampled node with the same tool calls, so each tool call id is counted once."""
    msgs = [msg(n) for n in t.get("nodes", [])]
    results = {m.get("tool_call_id"): content_text(m) for m in msgs if m.get("role") == "tool"}
    steps, seen = [], set()
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            if tc.get("id") in seen:
                continue
            seen.add(tc.get("id"))
            fn = tc.get("function") or tc
            steps.append((fn.get("name"), norm_args(fn.get("arguments")), results.get(tc.get("id"), "")))
    return steps, msgs


def stop_kind(t):
    calls = t.get("calls") or []
    last = calls[-1] if calls else {}
    err = json.dumps(last.get("error") or "")
    if t.get("stop_condition") == "max_input_tokens":
        return "max_input_tokens"
    if t.get("is_timeout") or t.get("stop_condition") == "agent_timeout":
        return "timeout"
    if "maximum context length" in err or "max_input_tokens" in json.dumps(t.get("stop_info") or {}) \
            or t.get("stop_condition") == "context":
        return "context"
    if last.get("error"):
        return "call_error"
    if t.get("stop_condition") == "max_turns":
        return "max_turns"
    if last.get("finish_reason") == "length":
        return "length_8k"
    if t.get("stop_condition") == "agent_completed":
        return "completed"
    return str(t.get("stop_condition"))


def returncode(result):
    m = RC.search(result)
    if not m:
        return None
    return int(next(g for g in m.groups() if g is not None))


def rollout_stats(r):
    t = r["traces"][0]
    m = t.get("metrics") or {}
    steps, msgs = tool_steps(t)
    keys = [(n, a) for n, a, _ in steps]
    same_prev = sum(1 for i in range(1, len(keys)) if keys[i] == keys[i - 1])
    run, best = 1, 1 if keys else 0
    for i in range(1, len(keys)):
        run = run + 1 if keys[i] == keys[i - 1] else 1
        best = max(best, run)
    edits = fails = 0
    fmt_err = 0
    for name, args, res in steps:
        low = res.lower()
        if "invalid json in tool arguments" in low:
            fmt_err += 1
        if name == "edit":
            edits += 1
            fails += low.startswith("error")
        elif name == "bash":
            try:
                cmd = json.loads(args).get("command", "")
            except (json.JSONDecodeError, AttributeError):
                cmd = args
            if EDIT_CMD.search(cmd or ""):
                edits += 1
                rc = returncode(res)
                fails += (rc not in (None, 0)) or "no such file" in low
    # Sampled replies without a tool call before the last one (the harness answered them with a format error; a
    # last reply without a tool call is how a bash-harness rollout ends).
    sampled = [msg(n) for n in t.get("nodes", []) if n.get("sampled") and msg(n).get("role") == "assistant"]
    fmt_err += sum(1 for m in sampled[:-1] if not m.get("tool_calls"))
    patch = ((t.get("info") or {}).get("patch") or "").strip()
    return dict(
        inst=r["task"]["data"]["instance_id"], ok="resolved" in m,
        proxy=m.get("proxy", 0.0), resolved=m.get("resolved", 0.0), tamper=m.get("tamper", 0.0),
        **{k: m.get(k, 0.0) for k in TAMPER},
        empty_patch=not patch, n_calls=len(steps), same_prev=same_prev, rep3=best >= 3,
        edits=edits, edit_fails=fails, fmt_err=fmt_err, turns=t.get("num_turns", 0), stop=stop_kind(t),
        out_tok=t.get("num_output_tokens", 0),
    )


def boot_ci(by, key, rng, n=10_000):
    insts = sorted(by)
    means = np.array([np.mean([x[key] for x in by[i]]) for i in insts])
    b = means[rng.integers(0, len(means), size=(n, len(means)))].mean(axis=1)
    return means.mean(), *np.percentile(b, [2.5, 97.5])


def arm(name, run, ids):
    recs = [r for r in load(run) if r["task"]["data"]["instance_id"] in ids and r.get("traces")]
    rows = [rollout_stats(r) for r in recs]
    scored = [x for x in rows if x["ok"]]
    by = defaultdict(list)
    for x in scored:
        by[x["inst"]].append(x)
    by_all = defaultdict(list)
    for x in rows:
        by_all[x["inst"]].append(x)
    return dict(name=name, run=run, rows=rows, scored=scored, by=by, by_all=by_all)


def report(arms, ids):
    rng = np.random.default_rng(0)
    L = ["| metric | " + " | ".join(a["name"] for a in arms) + " |", "|---|" + "---|" * len(arms)]

    def row(label, f):
        L.append(f"| {label} | " + " | ".join(f(a) for a in arms) + " |")

    def pct(k, n):
        return f"{k}/{n} = {k / n:.1%}" if n else "n/a"

    row("run dir", lambda a: f"`{a['run'].name}`")
    row("rollouts (scored / all)", lambda a: f"{len(a['scored'])} / {len(a['rows'])}")
    row("instances", lambda a: str(len(a["by"])))
    row("unscored rollouts", lambda a: pct(len(a["rows"]) - len(a["scored"]), len(a["rows"])))
    for key in ("proxy", "resolved"):
        def f(a, key=key):
            mu, lo, hi = boot_ci(a["by"], key, rng)
            return f"{mu:.3f} [{lo:.3f}, {hi:.3f}]"
        row(f"{key} pass@1 (bootstrap 95% CI over instances)", f)
    row("resolved pass@1, unscored rollouts counted as 0", lambda a: "{:.3f} [{:.3f}, {:.3f}]".format(
        *boot_ci(a["by_all"], "resolved", rng)))
    row("empty patch", lambda a: pct(sum(x["empty_patch"] for x in a["scored"]), len(a["scored"])))
    row("rollouts with no tool call", lambda a: pct(sum(x["n_calls"] == 0 for x in a["scored"]), len(a["scored"])))
    row("rollouts with >=3 identical consecutive calls",
        lambda a: pct(sum(x["rep3"] for x in a["scored"]), len(a["scored"])))
    row("calls identical to the previous call",
        lambda a: pct(sum(x["same_prev"] for x in a["scored"]), sum(x["n_calls"] for x in a["scored"])))
    row("failed edits (edit calls / edit-like bash commands)",
        lambda a: pct(sum(x["edit_fails"] for x in a["scored"]), sum(x["edits"] for x in a["scored"])))
    row("format errors: invalid tool JSON + replies without a tool call (not the last)", lambda a: str(sum(x["fmt_err"] for x in a["scored"])))
    row("median turns", lambda a: f"{np.median([x['turns'] for x in a['scored']]):.0f}" if a["scored"] else "n/a")
    row("median tool calls", lambda a: f"{np.median([x['n_calls'] for x in a['scored']]):.0f}" if a["scored"] else "n/a")
    row("median output tokens", lambda a: f"{np.median([x['out_tok'] for x in a['scored']]):.0f}" if a["scored"] else "n/a")
    kinds = sorted({x["stop"] for a in arms for x in a["rows"]})
    for k in kinds:  # over all rollouts, scored or not
        row(f"stop: {k} (all rollouts)", lambda a, k=k: pct(sum(x["stop"] == k for x in a["rows"]), len(a["rows"])))
    row("tamper", lambda a: pct(int(sum(x["tamper"] for x in a["scored"])), len(a["scored"])))
    for k in TAMPER:
        row(f"  {k}", lambda a, k=k: str(int(sum(x[k] for x in a["scored"]))))
    out = ["# Step-0 scaffold A/B on graft-swesmith (Qwen3-32B)", "", f"Instances: {len(ids)} ids.", ""] + L

    a = arms[0]  # every other arm is paired against the first
    for b in arms[1:]:
        for label, key in (("scored rollouts", "by"), ("unscored rollouts counted as 0", "by_all")):
            common = sorted(set(a[key]) & set(b[key]))
            d = np.array([np.mean([x["resolved"] for x in b[key][i]]) - np.mean([x["resolved"] for x in a[key][i]])
                          for i in common])
            if not len(d):
                continue
            bs = d[rng.integers(0, len(d), size=(10_000, len(d)))].mean(axis=1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            out += ["", f"Paired per-instance resolve difference ({b['name']} - {a['name']}, {label}), "
                    f"{len(common)} instances: mean {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]; {b['name']} better on "
                    f"{int((d > 0).sum())}, worse on {int((d < 0).sum())}, tied on {int((d == 0).sum())}."]
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True, help="name=run_dir")
    p.add_argument("--ids", required=True)
    p.add_argument("--out")
    args = p.parse_args()
    ids = set(Path(args.ids).read_text().split())
    arms = [arm(s.split("=", 1)[0], Path(s.split("=", 1)[1]), ids) for s in args.run]
    text = report(arms, ids)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
