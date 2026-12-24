"""Calculate observed AgentX coordinates from per-request AIPerf JSONL.

P90 normalized interactivity includes time to first token. Take the
percentile of seconds per generated token before taking the reciprocal.
Count all prompt tokens, including cache hits. Use all physical GPUs,
including both prefill and decode workers in a disaggregated deployment.
This is a measurement utility. It does not qualify a run or compare engines.
"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median, quantiles


def _breakdown(records, p90):
    # Condition on the end-to-end ratio before summarizing TTFT, so that a
    # short response and a long response contribute one observation each.
    def describe(group):
        return dict(
            requests=len(group),
            median_output_tokens=median(row[1] for row in group),
            median_ttft_ms=median(row[2] for row in group),
            median_ttft_fraction=median(row[3] for row in group),
            at_least_half_ttft=sum(row[3] >= 0.5 for row in group),
        )

    def percentile(k):
        if len(records) == 1:
            return records[0][0]
        return quantiles([r[0] for r in records], n=100, method="inclusive")[k - 1]

    lo, hi = percentile(88), percentile(92)
    nearby = [r for r in records if lo <= r[0] <= hi]
    return dict(
        at_or_above_p90=describe([r for r in records if r[0] >= p90]),
        p88_to_p92=describe(nearby) if nearby else None,
    )


def rates(rows, physical_gpus, *, breakdown=False):
    if type(physical_gpus) is not int or physical_gpus < 1:
        raise ValueError("Expected the number of physical GPUs")
    inputs = outputs = 0
    first = last = None
    normalized = []
    records = []
    skipped = Counter()
    for row in rows:
        meta = row["metadata"]
        phase = meta.get("benchmark_phase") or meta.get("phase_kind")
        if (
            phase not in ("profiling", "warmup")
            or meta.get("phase_kind", phase) != phase
        ):
            raise ValueError("Unknown or inconsistent profiling phase")
        if phase == "warmup":
            skipped["warmup"] += 1
            continue
        if any(
            e is not None and e is not False and e != ""
            for e in (row.get("error"), meta.get("error"))
        ):
            skipped["error"] += 1
            continue
        flag = next(
            (
                key
                for key in ("was_failed", "was_cancelled", "context_overflow_skip")
                if meta.get(key, False) is not False
            ),
            None,
        )
        if flag:
            skipped[flag] += 1
            continue
        start, end = meta["request_start_ns"], meta["request_end_ns"]
        if type(start) is not int or type(end) is not int or not 0 < start < end:
            raise ValueError("Invalid request interval")
        first = start if first is None else min(start, first)
        last = end if last is None else max(end, last)
        m = row["metrics"]
        prompt, reply, latency = (
            m[k]
            for k in (
                "input_sequence_length",
                "output_sequence_length",
                "request_latency",
            )
        )
        if any(
            v["unit"] != "tokens" or type(v["value"]) is not int or v["value"] < 0
            for v in (prompt, reply)
        ):
            raise ValueError("Invalid token counts")
        ms = latency["value"]
        if (
            latency["unit"] != "ms"
            or type(ms) not in (int, float)
            or not math.isfinite(ms)
            or ms <= 0
            or not reply["value"]
        ):
            raise ValueError("Invalid latency or empty response")
        normalized.append(ms / 1000 / reply["value"])
        if breakdown:
            first_token = m.get("time_to_first_token") or {}
            ttft = first_token.get("value")
            if (
                first_token.get("unit") != "ms"
                or type(ttft) not in (int, float)
                or not 0 <= ttft <= ms
            ):
                raise ValueError("Missing or invalid TTFT")
            records.append((normalized[-1], reply["value"], ttft, ttft / ms))
        inputs += prompt["value"]
        outputs += reply["value"]
    if not normalized:
        raise ValueError("No successful profiling requests")
    duration = (last - first) / 1e9
    p90 = (
        quantiles(normalized, n=10, method="inclusive")[8]
        if len(normalized) > 1
        else normalized[0]
    )
    point = dict(
        completed=len(normalized),
        excluded=dict(skipped),
        physical_gpus=physical_gpus,
        input_tokens=inputs,
        generated_tokens=outputs,
        duration_seconds=duration,
        p90_e2e_norm_intvty=1 / p90,
        total_tps_per_gpu=(inputs + outputs) / duration / physical_gpus,
        generated_tps_per_gpu=outputs / duration / physical_gpus,
    )
    if breakdown:
        point["latency_breakdown"] = _breakdown(records, p90)
    return point


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-gpus", type=int, required=True)
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="Summarize TTFT shares for slow normalized responses and near P90, including ties",
    )
    parser.add_argument("exports", type=Path, nargs="+")
    args = parser.parse_args()
    for index, path in enumerate(args.exports):
        with path.open() as f:
            point = rates(
                (json.loads(line) for line in f if line.strip()),
                args.physical_gpus,
                breakdown=args.breakdown,
            )
        print(json.dumps(dict(index=index, **point), allow_nan=False))


if __name__ == "__main__":
    main()
