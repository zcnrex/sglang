"""Check consecutive AgentX counter windows with prefill but no decode.

Whole one-second TP0 counter bins only. Request intervals exclude TTFT.
These are scrape bins, not timestamps of kernel launches or individual tokens.
"""

import argparse
from bisect import bisect_left, bisect_right
import json
from math import isfinite
from pathlib import Path
from statistics import median, quantiles


def series(data, name, **labels):
    matches = [
        s
        for s in data["metrics"]["sglang:" + name]["series"]
        if s["labels"]["tp_rank"] == "0"
        and all(s["labels"].get(k) == v for k, v in labels.items())
    ]
    if len(matches) != 1 or not matches[0].get("timeslices"):
        raise ValueError(f"Expected one TP0 series with timeslices for {name}")
    return matches[0]["timeslices"]


def windows(data):
    counters = [
        series(data, "cuda_graph_passes", mode="decode_cuda_graph"),
        series(data, "realtime_spec_verify_calls"),
        series(data, "realtime_tokens", mode="decode"),
        series(data, "forward_execution_seconds", category="target_verify"),
        series(data, "realtime_tokens", mode="prefill_compute"),
        series(data, "forward_execution_seconds", category="extend"),
    ]
    prev = None
    if len(set(map(len, counters))) != 1:
        raise ValueError("Mismatched counter lengths")
    for group in zip(*counters):
        start, end = group[0]["start_ns"], group[0]["end_ns"]
        if any((s["start_ns"], s["end_ns"]) != (start, end) for s in group) or (
            prev is not None and prev != start
        ):
            raise ValueError("Misaligned timestamps")
        prev = end
        if not all(s.get("is_complete", True) for s in group):
            continue
        vals = [s["total"] for s in group]
        if end - start != 10**9 or not all(isfinite(v) and v >= 0 for v in vals):
            raise ValueError("Invalid counter slice")
        yield start, end, all(x == 0 for x in vals[:4]) and min(vals[4:]) > 0, vals[-1]


def active(requests):
    for r in requests:
        m = r["metadata"]
        if (
            (m.get("benchmark_phase") or m.get("phase_kind")) != "profiling"
            or any(
                m.get(k)
                for k in (
                    "was_cancelled",
                    "was_failed",
                    "error",
                    "context_overflow_skip",
                )
            )
            or r.get("error")
        ):
            continue
        f = r["metrics"]
        latency = f["request_latency"]
        first = f["time_to_first_token"]
        size = f["output_sequence_length"]["value"]
        if (
            first["unit"] != "ms"
            or latency["unit"] != "ms"
            or not 0 <= first["value"] <= latency["value"]
            or not isfinite(latency["value"])
            or not isfinite(size)
            or not size > 0
            or m["request_end_ns"] < m["request_start_ns"]
        ):
            raise ValueError("Invalid response")
        yield (
            m["request_start_ns"] + round(first["value"] * 1e6),
            m["request_end_ns"],
            latency["value"] / size,
        )


def exposure(bins, spans, margin_ms=10):
    if not isfinite(margin_ms) or margin_ms < 0:
        raise ValueError("Invalid margin")
    margin = round(1e6 * margin_ms)
    # Count spanning responses with a difference array. A prefix sum of
    # prefill-only bins provides the inverse mapping for each response.
    slices = list(bins)
    starts = [x[0] for x in slices]
    ends = [x[1] for x in slices]
    if any(a >= b for a, b in zip(starts, ends)) or any(
        a > b for a, b in zip(ends, starts[1:])
    ):
        raise ValueError("Invalid slice boundaries")
    quiet_prefix = [0]
    for _, _, quiet, _ in slices:
        quiet_prefix.append(quiet_prefix[-1] + int(quiet))
    delta = [0] * (len(slices) + 1)
    seen = []
    for a, b, _ in spans:
        i = bisect_left(starts, a + margin)
        j = bisect_right(ends, b - margin)
        seen.append(quiet_prefix[j] - quiet_prefix[i] if j > i else 0)
        if j > i:
            delta[i] += 1
            delta[j] -= 1
    eligible = peak = streak = busy = previous = hits = 0
    work = []
    for i, (start, end, quiet, extend) in enumerate(slices):
        hits += delta[i]
        if hits:
            busy += 1
        if not quiet or not hits:
            streak = 0
            continue
        streak = streak + 1 if previous == start else 1
        peak = max(peak, streak)
        previous = end
        work.append(extend)
        eligible += hits >= 8
    if not busy or len(spans) < 2:
        raise ValueError("No aligned requests")
    q = quantiles([x[2] for x in spans], n=100, method="inclusive")
    band = [n for n, (_, _, v) in zip(seen, spans) if q[87] <= v <= q[91]]
    return dict(
        complete=len(slices),
        streaming=busy,
        quiet=len(work),
        quiet_with_eight=eligible,
        longest_run=peak,
        median_extend_s=median(work) if work else None,
        responses=len(spans),
        exposed=sum(x > 0 for x in seen),
        p88_92=len(band),
        p88_92_exposed=sum(x > 0 for x in band),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("point", type=Path)
    parser.add_argument("--margin-ms", type=float, default=10)
    args = parser.parse_args()
    with (args.point / "profile_export.jsonl").open() as f:
        rows = list(active(map(json.loads, f)))
    with (args.point / "server_metrics_export.json").open() as f:
        print(json.dumps(exposure(windows(json.load(f)), rows, args.margin_ms)))
