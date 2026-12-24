import unittest
from pathlib import Path

import mlapack


class Direct16Test(unittest.TestCase):
    def test_variant(self):
        header = (
            Path(__file__).resolve().parents[2]
            / "python/sglang/kernels/jit/csrc/dsa/flashmla_token_pack.cuh"
        ).read_text()
        code = mlapack.variant_source("direct16", header)
        self.assertEqual(code.count("namespace direct16 {"), 1)
        self.assertIn("kSmemBytes = 10240 * sizeof(int32_t)", code)
        self.assertIn("uint32_t(slot) > direct16::kMask", code)
        self.assertIn("width == 10240", code)
        self.assertNotIn("atomicCAS", code)
        self.assertEqual(code.count("prepare_kernel_direct16"), 3)
        self.assertIn("params.packed_q", code)
        self.assertEqual(code.count("{"), code.count("}"))
        other = mlapack.variant_source("smem4", header)
        self.assertNotIn("direct16", other)
        self.assertIn("kSmemBytes = kTable *", other)

    def test_long_rejected(self):
        with self.assertRaisesRegex(ValueError, "bounded"):
            mlapack.benchmark(
                {"direct16": None}, 1024, 17408, 311, True, causal_prefix=16384
            )
