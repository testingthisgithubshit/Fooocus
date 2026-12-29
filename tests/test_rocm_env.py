import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules import rocm_env as r

ROCM = {"hip": "7.0.0", "cuda": None, "version": "2.13.0+rocm10.0.0"}
CUDA = {"hip": None, "cuda": "12.8", "version": "2.11.0+cu128"}
CPU = {"hip": None, "cuda": None, "version": "2.14.1+cpu"}


class TestEnv(unittest.TestCase):
    def test_detect(self):
        self.assertTrue(r.is_rocm_build(ROCM))
        self.assertTrue(r.is_rocm_build({"hip": None, "cuda": None, "version": "2.13.0+rocm10.0.0"}))
        self.assertFalse(r.is_rocm_build(CUDA))
        self.assertFalse(r.is_rocm_build(CPU))

    def test_rocm_sets_vars(self):
        env = {}
        res = r.setup_rocm_env(argv=["launch.py"], info=ROCM, environ=env, log=None)
        self.assertEqual(env[r.AOTRITON_ENV], "1")
        self.assertEqual(env[r.MIOPEN_FIND_ENV], "FAST")
        self.assertTrue(res["rocm_build"])

    def test_user_values_kept(self):
        env = {r.AOTRITON_ENV: "0", r.MIOPEN_FIND_ENV: "NORMAL"}
        r.setup_rocm_env(argv=[], info=ROCM, environ=env, log=None)
        self.assertEqual(env[r.AOTRITON_ENV], "0")
        self.assertEqual(env[r.MIOPEN_FIND_ENV], "NORMAL")

    def test_opt_out(self):
        env = {}
        r.setup_rocm_env(argv=["launch.py", r.OPT_OUT_FLAG], info=ROCM, environ=env, log=None)
        self.assertNotIn(r.AOTRITON_ENV, env)
        self.assertEqual(env[r.MIOPEN_FIND_ENV], "FAST")

    def test_nvidia_and_cpu_untouched(self):
        for info in (CUDA, CPU):
            env = {}
            r.setup_rocm_env(argv=[], info=info, environ=env, log=None)
            self.assertEqual(env, {})


class TestVaeDtype(unittest.TestCase):
    def c(self, **kw):
        base = dict(is_nvidia=False, is_rocm=False, arch="", bf16_supported=False)
        base.update(kw)
        return r.choose_vae_dtype(**base)

    def test_rdna4(self):
        self.assertEqual(self.c(is_rocm=True, arch="gfx1200", bf16_supported=True), "bf16")
        self.assertEqual(self.c(is_rocm=True, arch="gfx1200:sramecc+:xnack-", bf16_supported=True), "bf16")

    def test_rdna3(self):
        self.assertEqual(self.c(is_rocm=True, arch="gfx1100", bf16_supported=True), "bf16")
        self.assertEqual(self.c(is_rocm=True, arch="gfx1151", bf16_supported=True), "bf16")

    def test_rdna2_stays_fp32(self):
        self.assertEqual(self.c(is_rocm=True, arch="gfx1030", bf16_supported=True), "fp32")

    def test_no_bf16_support(self):
        self.assertEqual(self.c(is_rocm=True, arch="gfx1200", bf16_supported=False), "fp32")

    def test_overrides(self):
        self.assertEqual(self.c(is_rocm=True, arch="gfx1200", bf16_supported=True, flag_fp32=True), "fp32")
        self.assertEqual(self.c(is_rocm=True, arch="gfx1030", bf16_supported=True, flag_bf16=True), "bf16")
        self.assertEqual(self.c(is_rocm=True, arch="gfx1200", bf16_supported=True, flag_fp16=True), "fp16")
        self.assertEqual(self.c(is_rocm=True, arch="gfx1200", bf16_supported=True, vae_in_cpu=True), "fp32")
        self.assertEqual(self.c(is_nvidia=True, nvidia_major=8, bf16_supported=True, flag_fp32=True), "fp32")

    def test_nvidia_unchanged(self):
        self.assertEqual(self.c(is_nvidia=True, nvidia_major=8, bf16_supported=True), "bf16")
        self.assertEqual(self.c(is_nvidia=True, nvidia_major=7, bf16_supported=True), "fp32")
        self.assertEqual(self.c(is_nvidia=True, nvidia_major=8, bf16_supported=False), "fp32")

    def test_cpu(self):
        self.assertEqual(self.c(), "fp32")

    def test_intel(self):
        self.assertEqual(self.c(is_intel_xpu=True), "bf16")


class TestOffload(unittest.TestCase):
    def test_big_gpu_auto_off(self):
        self.assertFalse(r.decide_offload(16304, True)[0])
        self.assertFalse(r.decide_offload(12288, True)[0])

    def test_small_gpu_default_on(self):
        self.assertTrue(r.decide_offload(6144, True)[0])
        self.assertTrue(r.decide_offload(8192, True)[0])
        self.assertTrue(r.decide_offload(12287, True)[0])

    def test_cpu_keeps_default(self):
        self.assertTrue(r.decide_offload(32000, False)[0])

    def test_explicit_flags(self):
        self.assertTrue(r.decide_offload(16304, True, always_flag=True)[0])
        self.assertFalse(r.decide_offload(6144, True, disable_flag=True)[0])
        self.assertTrue(r.decide_offload(16304, True, disable_flag=True, always_flag=True)[0])


class TestTiling(unittest.TestCase):
    GB = 1024 ** 3

    def test_fits(self):
        self.assertFalse(r.should_tile_decode(4 * self.GB, 8 * self.GB))

    def test_does_not_fit(self):
        self.assertTrue(r.should_tile_decode(4 * self.GB, 3 * self.GB))
        self.assertTrue(r.should_tile_decode(4 * self.GB, 4.2 * self.GB))  # margin

    def test_cpu(self):
        self.assertFalse(r.should_tile_decode(40 * self.GB, 1 * self.GB, is_gpu=False))


if __name__ == "__main__":
    unittest.main()
