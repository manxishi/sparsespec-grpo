"""Pinned SparseSpec source preparation; pure Python so the image can build on CPU.

All patches are confined to our third-party checkout. Shared experiment code is
unchanged. Exact source matching makes upstream changes fail instead of silently
applying an obsolete patch.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SPARSESPEC_COMMIT = "5c9616c9af109ecec0fdf193221d3f5be6f05922"
FLASHINFER_COMMIT = "fd1c44a4f76431e019f796ba561c786edf5e8e7f"
RAFT_COMMIT = "c12777506b609275681b95fb147d8625fc452345"
RAPIDS_CMAKE_COMMIT = "84f8cf8386ac56e3f4f9400f44e752345d8c2997"
SOURCE_ROOT = "/opt/SparseSpec"
PATCH_VERSION = 1


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"Expected one patch location in {path}; got {text.count(old)}")
    path.write_text(text.replace(old, new, 1))


def patch_source(root: Path) -> None:
    # A single-GPU engine never uses custom all-reduce; avoid importing vLLM's
    # incompatible CUDA extension merely to import SparseSpec's model module.
    path = root / "serve/distribute/communicator.py"
    replace_once(path, "from serve.distribute.custom_all_reduce import CustomAllreduce\n", "")
    replace_once(path, '            case "customized":\n                ranks =',
                 '            case "customized":\n                from serve.distribute.custom_all_reduce import CustomAllreduce\n\n                ranks =')

    # Upstream gates q_norm/k_norm on model_name. Local HF snapshot paths do not
    # necessarily contain 'qwen3'. Use the architecture in config.json instead.
    replace_once(root / "serve/model/config.py", '''        ac = AutoConfig.from_pretrained(name, trust_remote_code=True)
        ret = cls._from_hf_config_dict(ac.to_dict())
        ret.model_name = name
''', '''        if os.path.isfile(name):
            with open(name) as fh:
                cfg = json.load(fh)
        else:
            cfg = AutoConfig.from_pretrained(name, trust_remote_code=False).to_dict()
        ret = cls._from_hf_config_dict(cfg)
        ret.model_name = str(cfg.get("model_type", "")) + ":" + name
''')


def prepare_source() -> None:
    root = Path(SOURCE_ROOT)
    subprocess.run(["git", "clone", "https://github.com/sspec-project/SparseSpec.git", str(root)], check=True, timeout=300)
    subprocess.run(["git", "checkout", SPARSESPEC_COMMIT], cwd=root, check=True, timeout=60)
    subprocess.run(["git", "submodule", "update", "--init", "--recursive", "3rdparty/flashinfer", "3rdparty/raft"],
                   cwd=root, check=True, timeout=900)
    for folder, expected in ((root, SPARSESPEC_COMMIT), (root / "3rdparty/flashinfer", FLASHINFER_COMMIT), (root / "3rdparty/raft", RAFT_COMMIT)):
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=folder, text=True).strip()
        if actual != expected:
            raise RuntimeError(f"Source revision mismatch in {folder}: {actual}")
    patch_source(root)


def build_dependencies() -> None:
    """Configure the pinned RAFT headers/dependencies and install custom FlashInfer."""
    subprocess.run([
        "cmake", "-S", f"{SOURCE_ROOT}/3rdparty/raft/cpp", "-B", "/opt/raft-build", "-G", "Ninja",
        "-DCMAKE_INSTALL_PREFIX=/opt/raft", "-DCMAKE_INSTALL_LIBDIR=lib",
        "-DCMAKE_CUDA_ARCHITECTURES=90", "-DCMAKE_BUILD_TYPE=Release",
        f"-Drapids-cmake-sha={RAPIDS_CMAKE_COMMIT}",
        "-DBUILD_TESTS=OFF", "-DBUILD_PRIMS_BENCH=OFF", "-DRAFT_COMPILE_LIBRARY=OFF",
        "-DBUILD_SHARED_LIBS=ON",
    ], check=True, timeout=1200)
    subprocess.run(["cmake", "--build", "/opt/raft-build", "--parallel", "4", "--target", "install"],
                   check=True, timeout=900)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-build-isolation", "-e",
                    f"{SOURCE_ROOT}/3rdparty/flashinfer"], check=True, timeout=300)
    if not Path("/opt/raft/lib/librmm.so").exists():
        raise RuntimeError("RAFT build did not install /opt/raft/lib/librmm.so required by SparseSpec")
