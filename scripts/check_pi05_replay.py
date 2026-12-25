#!/usr/bin/env python3
"""Compare local PI0.5 foreground responses across capture, replay and input changes."""

import argparse
import hashlib
import json
import math
import urllib.request
from pathlib import Path


def observe(port, directory, timings=None):
    files = [directory / name for name in ("scene.png", "wrist.png", "input.json")]
    sample = json.loads(files[-1].read_text(encoding="utf-8-sig"))
    state = sample["state_padded"]
    if len(state) != 32 or not all(math.isfinite(v) for v in state):
        raise ValueError("Expected 32 finite normalized/padded state values")
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in files]

    def request(route, data, method="POST"):
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/foreground/{route}",
            data=json.dumps(data).encode(),
            headers={"Content-Type": "application/json"},
            method=method,
        )
        with urllib.request.urlopen(req, timeout=300) as response:
            return json.load(response)

    request("reset", {})
    for path in files[:2]:
        request("image", {"path": str(path.resolve())})
    request("state", {"state": ",".join(map(str, state))}, "PUT")
    result = request("infer", {"text": sample["instruction"]})
    rows = result["action_final_raw"]
    if len(rows) != 10 or any(len(row) != 32 for row in rows):
        raise ValueError("Expected a 10 x 32 action chunk")
    action = [v for row in rows for v in row]
    if not all(math.isfinite(v) for v in action):
        raise ValueError("Non-finite action")
    if timings is not None:
        row = {name: result[name] for name in ("vit_ms", "encode_ms", "decode_ms")}
        if not all(math.isfinite(v) and v >= 0 for v in row.values()):
            raise ValueError("Invalid stage time")
        row["model_ms"] = sum(row.values())
        timings.append(row)
    return {"inputs": hashes, "action": action}


def summarize(rows):
    for name in rows[0]:
        values = sorted(row[name] for row in rows)

        def percentile(p):
            index = (len(values) - 1) * p
            lo = math.floor(index)
            return values[lo] + (index - lo) * (values[math.ceil(index)] - values[lo])

        print(f"{name}: P50={percentile(0.5):.2f} P90={percentile(0.9):.2f} max={values[-1]:.2f}")


def compare(actual, reference):
    if len(reference) != len(actual):
        raise ValueError("Different number of observations")
    for i, (got, ref) in enumerate(zip(actual, reference)):
        if got["inputs"] != ref["inputs"]:
            raise ValueError(f"Observation {i}: different inputs")
        x, y = got["action"], ref["action"]
        if len(y) != len(x) or not all(math.isfinite(v) for v in y):
            raise ValueError("Invalid reference action")
        error = max(abs(a - b) for a, b in zip(x, y))
        norm = math.hypot(*x) * math.hypot(*y)
        cosine = sum(a * b for a, b in zip(x, y)) / norm if norm else None
        print(f"Observation {i}: max_abs={error}, cosine={cosine}")
        if x != y:
            raise ValueError("Raw actions differ from the eager reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path, help="First observation directory")
    parser.add_argument("b", type=Path, help="Different observation with the same input shapes")
    parser.add_argument("--port", type=int, default=8080)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save", type=Path, help="Write eager actions to a new file")
    mode.add_argument("--compare", type=Path, help="Compare with saved eager actions")
    parser.add_argument("--timings", type=Path, help="Save stage times for A after the replay check")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeat", type=int, default=50)
    args = parser.parse_args()
    if args.timings and (not args.compare or args.warmup < 0 or args.repeat < 1):
        parser.error("--timings requires --compare, nonnegative warmup and positive repeat")
    output = args.save or args.timings
    if output and output.exists():
        parser.error(f"Output already exists: {output}")
    results = [observe(args.port, d) for d in (args.a, args.a, args.b, args.a)]
    if results[0] != results[1] or results[0] != results[3]:
        raise ValueError("Repeated or restored input produced different outputs")
    if results[0]["action"] == results[2]["action"]:
        raise ValueError("Changed input produced identical actions. Check the fixtures and input refresh.")
    if args.save:
        with args.save.open("x", encoding="utf-8") as f:
            json.dump(results, f, allow_nan=False)
    else:
        compare(results, json.loads(args.compare.read_text(encoding="utf-8")))

    if args.timings:
        rows = []
        for i in range(args.warmup + args.repeat):
            actual = observe(args.port, args.a, rows if i >= args.warmup else None)
            if actual != results[0]:
                raise ValueError(f"Input or output changed during request {i}")
        with args.timings.open("x", encoding="utf-8") as f:
            json.dump(rows, f, allow_nan=False)
        summarize(rows)


if __name__ == "__main__":
    main()
