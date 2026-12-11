"""Compiling the C++ physics core (CPU backend).

The library is built on first use into ``build/libbhray_cpu_<precision>.so`` at
the repository root (override with the environment variable BHRAY_BUILD_DIR)
and rebuilt automatically whenever a file in ``csrc/`` is newer than it.

Compiler choice: ``$CXX`` if set, otherwise the newest ``g++-NN`` on the PATH
(Homebrew GCC on macOS), then ``g++``, then ``c++``. The first one that can
compile a small OpenMP test is used. Apple clang has no OpenMP; if no compiler
supports it, the library is built single-threaded with a warning.
"""

import os
import re
import shutil
import subprocess
import tempfile
import warnings
from functools import cache
from pathlib import Path

CSRC = Path(__file__).resolve().parent / "csrc"
REPO = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("BHRAY_BUILD_DIR", REPO / "build"))

_OMP_TEST = """
#include <omp.h>
extern "C" int n_threads() { return omp_get_max_threads(); }
"""


def _candidate_compilers():
    """Compilers to try, best first."""
    if os.environ.get("CXX"):
        yield os.environ["CXX"]
    # Versioned GCC (e.g. Homebrew's g++-15), newest first.
    versioned = set()
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if os.path.isdir(d):
            for name in os.listdir(d):
                if re.fullmatch(r"g\+\+-\d+", name):
                    versioned.add(name)
    yield from sorted(versioned, key=lambda n: int(n.split("-")[1]), reverse=True)
    yield "g++"
    yield "c++"


def _compiles(cxx, flags):
    """True if cxx can build a shared library from the OpenMP test with these flags."""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "t.cpp"
        src.write_text(_OMP_TEST)
        cmd = [cxx, "-shared", "-fPIC", *flags, str(src), "-o", str(Path(tmp) / "t.so")]
        try:
            return subprocess.run(cmd, capture_output=True).returncode == 0
        except OSError:
            return False


@cache
def find_compiler():
    """Return (compiler, openmp_flags)."""
    available = [c for c in _candidate_compilers() if shutil.which(c)]
    if not available:
        raise RuntimeError("no C++ compiler found (set CXX)")
    for cxx in available:
        if _compiles(cxx, ["-fopenmp"]):
            return cxx, ["-fopenmp"]
    warnings.warn(
        f"none of {available} supports OpenMP; building single-threaded "
        "(on macOS: brew install gcc, or set CXX=g++-15)"
    )
    return available[0], []


def build_cpu(precision="fp64", force=False):
    """Compile csrc/bhray_cpu.cpp if needed and return the library path."""
    if precision not in ("fp64", "fp32"):
        raise ValueError("precision must be 'fp64' or 'fp32'")
    lib = BUILD / f"libbhray_cpu_{precision}.so"
    sources = list(CSRC.glob("*.h")) + list(CSRC.glob("*.cpp"))
    newest = max(p.stat().st_mtime for p in sources)
    if lib.exists() and lib.stat().st_mtime > newest and not force:
        return lib

    cxx, omp = find_compiler()
    BUILD.mkdir(parents=True, exist_ok=True)
    tmp = lib.with_suffix(f".tmp{os.getpid()}.so")
    cmd = [cxx, "-O3", "-std=c++17", "-fPIC", "-shared", *omp]
    if precision == "fp32":
        cmd.append("-DBH_FP32")
    cmd += [str(CSRC / "bhray_cpu.cpp"), "-o", str(tmp)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"build failed:\n{' '.join(cmd)}\n{proc.stderr}")
    tmp.replace(lib)  # atomic, so a half-written library is never loaded
    return lib
