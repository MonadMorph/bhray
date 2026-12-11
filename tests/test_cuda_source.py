"""Syntax check of the GPU source without a GPU.

gpu.cuda_source() (bhray_cuda.cu with the physics files pasted in) is parsed
by the host C++ compiler with tests/cuda_host_stub.h standing in for the CUDA
keywords and intrinsics, and with __CUDACC_RTC__ defined so common.h takes its
CUDA branch, as under NVRTC. This catches typos and type errors in the
kernels on a laptop; it does not prove the code compiles under NVRTC or runs
correctly (tests/test_gpu.py does, on a GPU).
"""

import subprocess
from pathlib import Path

from bhray import build, gpu

STUB = Path(__file__).resolve().parent / "cuda_host_stub.h"


def test_cuda_source_parses_on_host(tmp_path):
    src = tmp_path / "bhray_cuda_expanded.cu"
    src.write_text(gpu.cuda_source())
    cxx, _ = build.find_compiler()
    cmd = [cxx, "-fsyntax-only", "-x", "c++", "-std=c++17", "-Wall", "-Wextra",
           "-D__CUDACC_RTC__", "-include", str(STUB), str(src)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    errors = [ln for ln in proc.stderr.splitlines() if "deployment version" not in ln]
    assert proc.returncode == 0 and not any("warning" in ln for ln in errors), "\n".join(errors)


def test_every_header_pasted_once():
    text = gpu.cuda_source()
    assert "#include \"" not in text
    assert text.count("#define BH_COMMON_H") == 1
