"""Run one program against a list of test statements, inside the rollout's runtime, with the standard library only
(compute nodes may be offline). argv[1] = JSON request {program, setup_code, tests, timeout}. Prints one JSON line:
{compiled, passed, total}. Stops at the first failing test: callers only need "all passed"."""

import contextlib
import io
import json
import resource
import signal
import sys


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def main() -> None:
    with open(sys.argv[1]) as f:
        request = json.load(f)
    timeout = max(int(request.get("timeout", 3)), 1)
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    signal.signal(signal.SIGALRM, _alarm)
    namespace = {"__name__": "__graft__"}
    result = {"compiled": True, "passed": 0, "total": len(request["tests"])}
    try:
        compile(request["program"], "<answer>", "exec")
    except Exception:
        result["compiled"] = False
        print(json.dumps(result))
        return
    sink = io.StringIO()
    try:
        signal.alarm(timeout)
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            exec(request.get("setup_code") or "", namespace)
            exec(request["program"], namespace)
        signal.alarm(0)
    except BaseException:
        signal.alarm(0)
        print(json.dumps(result))
        return
    for test in request["tests"]:
        try:
            signal.alarm(timeout)
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                exec(test, namespace)
            signal.alarm(0)
        except BaseException:
            signal.alarm(0)
            break
        result["passed"] += 1
    print(json.dumps(result))


if __name__ == "__main__":
    main()
