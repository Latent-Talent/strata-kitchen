"""Explicit developer build: python -m strata_kitchen.build."""
import argparse
import os
from pathlib import Path

import torch


def build(build_dir):
    if torch.version.cuda is None:
        raise RuntimeError("A CUDA-enabled PyTorch build is required")
    from torch.utils.cpp_extension import CUDA_HOME, load
    if CUDA_HOME is None:
        raise RuntimeError("CUDA toolkit and nvcc are required")
    if os.environ.get("TORCH_CUDA_ARCH_LIST", "8.9") != "8.9":
        raise RuntimeError("Phase 1 builds only for SM89; set TORCH_CUDA_ARCH_LIST=8.9")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
    build_dir = Path(build_dir).expanduser().resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name="strata_kitchen_cuda",
        sources=[str(Path(__file__).resolve().parent / "csrc" / name)
                 for name in ("moe_combine.cu", "gdn_step.cu", "packed_gemv.cu", "hyperconnection.cu", "qsa_indexed.cu", "qsa_select.cu", "strata_router.cu", "vhead_bitplane.cu")],
        extra_cuda_cflags=["-O3"],
        with_cuda=True,
        is_python_module=False,
        build_directory=str(build_dir),
        verbose=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", default=".build")
    args = parser.parse_args()
    directory = Path(args.build_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "extension-path.txt"
    marker.unlink(missing_ok=True)
    library = Path(build(directory)).resolve(strict=True)
    marker.write_text(str(library) + "\n", encoding="utf-8")
    print(f"STRATA_KITCHEN_EXTENSION={library}")
