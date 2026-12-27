import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import native_qwen as q


class NativeTests(unittest.TestCase):
    def test_quant_blocks(self):
        for kind,(count,size) in q.BLOCKS.items():
            block = bytes(size)
            x = q.decode(block,kind)
            self.assertEqual(x.size,count)
            self.assertTrue(np.all(x==0))
        block=np.float16(2).tobytes()+bytes([0xf0]*16)
        np.testing.assert_array_equal(q.decode(block,2).ravel(),[-16]*16+[14]*16)
        block=np.float16(1).tobytes()+bytes([255]*4)+bytes(16)
        np.testing.assert_array_equal(q.decode(block,6).ravel(),np.zeros(32))

    def test_dynamic_eviction_and_recovery(self):
        w=np.arange(24,dtype="f").reshape(4,6)
        x=np.ones((1,6),"f")
        with tempfile.TemporaryFile() as f, patch.object(q.psutil,"virtual_memory") as vm:
            f.write(w.tobytes())
            vm.return_value=SimpleNamespace(available=4096*q.MIB)
            cache=q.TierCache(f,{"proj":(w.shape,0,0,24)},32,0)
            try:
                for free in [4096,4096,650,4096]:
                    cache.last_check=0
                    vm.return_value=SimpleNamespace(available=free*q.MIB)
                    np.testing.assert_array_equal(cache.linear("proj",x),x@w.T)
                    self.assertLessEqual(cache.used,cache.limit)
                self.assertEqual(cache.hits,1)
                self.assertEqual(cache.evictions,1)
                self.assertEqual(cache.used,w.nbytes)
            finally:
                cache.close()

    def test_invalid_gguf(self):
        with tempfile.TemporaryFile() as f:
            f.write(b"HTML")
            f.seek(0)
            with self.assertRaises(ValueError):
                q.read_index(f)

    @unittest.skipUnless(os.getenv("HYBRIDTIER_TEST_GGUF"),"set HYBRIDTIER_TEST_GGUF to a Qwen2 Instruct GGUF")
    def test_real_decode_and_reuse(self):
        model=q.Qwen(os.environ["HYBRIDTIER_TEST_GGUF"],1024,0,2)
        try:
            messages=[{"role":"user","content":"What is 2+2? Answer with one number."}]
            first="".join(model.generate(messages,4))
            second="".join(model.generate(messages,4))
            self.assertTrue(first)
            self.assertEqual(first,second)
            self.assertGreater(model.reused,0)
            self.assertEqual(model.cache.gpu_calls,0)
        finally:
            model.close()
