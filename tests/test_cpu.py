import os
import unittest

import numpy as np

from native_qwen import BLOCKS, cpu_kernel, decode


class CpuKernel(unittest.TestCase):
    def test_packed_gemv(self):
        fn = cpu_kernel()
        if fn is None:
            if os.getenv("REQUIRE_HT_KERNEL"):
                self.fail("Compiled kernel was not loaded")
            self.skipTest("Optional AVX2 kernel unavailable")
        rng = np.random.default_rng(24)
        for kind in (2,6,7,8,12,13,14):
            with self.subTest(kind=kind):
                n, size = BLOCKS[kind]
                rows, width = 512, 512
                a = rng.integers(0,256,(rows*width//n,size),dtype="u1")
                fields = [208] if kind==14 else ([0,2] if kind in (7,12,13) else [0])
                for field in fields:
                    a[:,field:field+2] = rng.uniform(-.25,.25,len(a)).astype("<f2").view("u1").reshape(-1,2)
                data = a.tobytes()
                x = rng.normal(size=width).astype("f")
                out = np.empty(rows,"f")
                fn(data,x.ctypes.data,out.ctypes.data,rows,width,kind,2)
                ref = decode(data,kind).reshape(rows,width).astype("d") @ x.astype("d")
                np.testing.assert_allclose(out,ref,rtol=2e-4,atol=.004)
