import unittest

from decode_gaps import exposure, windows

NS = 10**9


def fixture():
    m = {}
    for name, labels, v in (
        ("cuda_graph_passes", {"mode": "decode_cuda_graph"}, 0),
        ("realtime_spec_verify_calls", {}, 0),
        ("realtime_tokens", {"mode": "decode"}, 0),
        ("forward_execution_seconds", {"category": "target_verify"}, 0),
        ("realtime_tokens", {"mode": "prefill_compute"}, 16384),
        ("forward_execution_seconds", {"category": "extend"}, 0.9),
    ):
        s = [
            dict(start_ns=i * NS, end_ns=(i + 1) * NS, total=v, is_complete=i != 5)
            for i in range(6)
        ]
        m.setdefault("sglang:" + name, {"series": []})["series"].append(
            dict(labels=dict(tp_rank="0", **labels), timeslices=s)
        )
    return {"metrics": m}


class Gaps(unittest.TestCase):
    def test_evidence_and_contiguity(self):
        d = fixture()
        d["metrics"]["sglang:realtime_tokens"]["series"][0]["timeslices"][2][
            "total"
        ] = 1
        result = exposure(windows(d), [(-NS, 9 * NS, 10)] * 8 + [(NS, 2 * NS, 22)])
        self.assertEqual(result["complete"], 5)
        self.assertEqual(result["quiet"], 4)
        self.assertEqual(result["quiet_with_eight"], 4)
        self.assertEqual(result["exposed"], 8)
        self.assertEqual(result["longest_run"], 2)

    def test_all_counters_required(self):
        for metric in fixture()["metrics"]:
            for i in range(len(fixture()["metrics"][metric]["series"])):
                d = fixture()
                x = d["metrics"][metric]["series"][i]["timeslices"][0]
                x["total"] = int(not x["total"])
                self.assertFalse(next(windows(d))[2])

    def test_misalignment(self):
        d = fixture()
        rows = d["metrics"]["sglang:cuda_graph_passes"]["series"]
        rows[0]["timeslices"][0]["start_ns"] += 1
        with self.assertRaisesRegex(ValueError, "Misaligned"):
            list(windows(d))
        rows.append(rows[0])
        with self.assertRaisesRegex(ValueError, "one TP0"):
            list(windows(d))

    def test_sweep_matches_direct_count(self):
        import random

        rng = random.Random(246)
        bins = [
            (i * NS, (i + 1) * NS, rng.randrange(2) == 1, 0.5)
            for i in range(60)
            if i != 18
        ]
        spans = [(a * NS, (a + rng.randrange(1, 14)) * NS, 1.0) for a in range(-1, 62)]
        for margin in (0, 10, 1000):

            def inside(x, y):
                return x[0] + margin * 10**6 <= y[0] and y[1] + margin * 10**6 <= x[1]

            r = exposure(bins, spans, margin)
            self.assertEqual(
                r["exposed"],
                sum(any(inside(x, y) and y[2] for y in bins) for x in spans),
            )
            self.assertEqual(
                r["quiet"], sum(y[2] and any(inside(x, y) for x in spans) for y in bins)
            )
