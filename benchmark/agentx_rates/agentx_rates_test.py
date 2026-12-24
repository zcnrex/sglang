import unittest
from agentx_rates import rates


def request(start=1, end=3, prompt=1000, output=100, **extra):
    return {
        "metadata": dict(
            benchmark_phase="profiling",
            request_start_ns=start * 10**9,
            request_end_ns=end * 10**9,
            **extra,
        ),
        "metrics": {
            "input_sequence_length": dict(value=prompt, unit="tokens"),
            "output_sequence_length": dict(value=output, unit="tokens"),
            "usage_prompt_cache_read_tokens": dict(value=prompt, unit="tokens"),
            "request_latency": dict(value=(end - start) * 1000, unit="ms"),
        },
    }


class Rates(unittest.TestCase):
    def test_inverse_latency_percentile_and_gpu_denominator(self):
        # Requests overlap. Compute the elapsed span, not the sum of latencies.
        data = rates([request(2, 6, 2000, 50), request()], 4)
        self.assertEqual(data["duration_seconds"], 5)
        self.assertEqual(data["generated_tps_per_gpu"], 7.5)
        self.assertEqual(data["total_tps_per_gpu"], 157.5)
        self.assertAlmostEqual(data["p90_e2e_norm_intvty"], 1 / 0.074)

    def test_exclusions_do_not_extend_interval(self):
        warm = request(end=10)
        warm["metadata"]["benchmark_phase"] = "warmup"
        data = rates(
            [
                warm,
                request(),
                request(end=11, was_cancelled=True),
                request(end=13, context_overflow_skip=True),
                request(end=15, was_failed=True),
                request(end=16, error="timeout"),
                dict(request(end=18), error="abort"),
            ],
            2,
        )
        self.assertEqual(data["completed"], 1)
        self.assertEqual(data["excluded"]["error"], 2)
        self.assertEqual(data["p90_e2e_norm_intvty"], 50)
        self.assertEqual(data["total_tps_per_gpu"], 275)

    def test_invalid(self):
        for bad in [
            [],
            [request(output=0)],
            [request(end=1)],
            [request(prompt=-1)],
            [request(phase_kind="warmup")],
            [request(was_failed=True)],
        ]:
            with self.assertRaises(ValueError):
                rates(bad, 1)
        for chips in (0, 1.5, True):
            with self.assertRaises(ValueError):
                rates([request()], chips)
        for ms in (float("nan"), 0, float("inf")):
            bad = request()
            bad["metrics"]["request_latency"]["value"] = ms
            with self.assertRaises(ValueError):
                rates([bad], 1)

    def test_breakdown_ranks_by_latency_per_output_and_includes_ties(self):
        rows = [
            request(output=n) for n in (1, 1, 50, 100, 100, 200, 300, 400, 500, 600)
        ]
        for i, row in enumerate(rows):
            row["metrics"]["time_to_first_token"] = dict(value=i * 200, unit="ms")
        data = rates(iter(rows + [request(was_cancelled=True)]), 4, breakdown=True)
        groups = data.pop("latency_breakdown")
        self.assertEqual(data, rates(rows + [request(was_cancelled=True)], 4))
        for group in groups.values():
            self.assertEqual(group["requests"], 2)
            self.assertEqual(group["median_ttft_ms"], 100)
            self.assertAlmostEqual(group["median_ttft_fraction"], 0.05)
            self.assertEqual(group["median_output_tokens"], 1)
            self.assertEqual(group["at_least_half_ttft"], 0)

    def test_breakdown_missing_boundary_and_invalid_ttft(self):
        a, b = request(output=1), request(output=2)
        for row in a, b:
            row["metrics"]["time_to_first_token"] = dict(value=2000, unit="ms")
        groups = rates([a, b], 1, breakdown=True)["latency_breakdown"]
        self.assertIsNone(groups["p88_to_p92"])
        self.assertEqual(groups["at_or_above_p90"]["at_least_half_ttft"], 1)
        single = rates([a], 1, breakdown=True)["latency_breakdown"]
        self.assertEqual(single["p88_to_p92"], single["at_or_above_p90"])
        for value in (None, -1, True, float("nan"), 2001):
            a["metrics"]["time_to_first_token"]["value"] = value
            with self.assertRaisesRegex(ValueError, "TTFT"):
                rates([a], 1, breakdown=True)
        with self.assertRaisesRegex(ValueError, "TTFT"):
            rates([request()], 1, breakdown=True)
