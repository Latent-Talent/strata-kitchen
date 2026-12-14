#!/usr/bin/env python3
"""Headless ComfyUI native integration qualification; never imports main.py."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("weights", "leases", "state")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def bootstrap(comfy_root, allocator):
    """Follow the inspected native startup order in this isolated worker.

    Do not import Strata Kitchen or torch until after AIMDO control.init.
    Do not start the server, import main.py, or discover custom nodes.
    """
    if "torch" in sys.modules:
        raise RuntimeError("torch imported before native initialization")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(comfy_root))
    sys.argv = [sys.argv[0], "--enable-dynamic-vram",
                "--cuda-malloc" if allocator == "cudaMallocAsync" else "--disable-cuda-malloc"]
    import comfy.options
    comfy.options.enable_args_parsing()
    from comfy.cli_args import args
    import comfy_aimdo.control as control
    import inspect
    # Older AIMDO builds used init() with no arguments. Select by signature
    # when introspection is possible, rather than swallowing an internal error.
    kwargs = {"simple_vram_headroom": None,
              "nvml_pressure": not getattr(args, "disable_nvml_pressure", False)}
    try:
        sig = inspect.signature(control.init)
    except (TypeError, ValueError):
        sig = None
    if sig is not None:
        kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters or
                  any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())}
    control.init(**kwargs)

    import torch
    import comfy.model_management as mm
    import comfy.memory_management as memory
    import comfy.model_patcher as mp

    if not Path(mm.__file__).resolve().is_relative_to(comfy_root):
        raise RuntimeError("Imported ComfyUI from a different installation")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("This qualification requires an SM89 CUDA GPU")
    if torch.cuda.get_allocator_backend() != allocator:
        raise RuntimeError("Requested allocator is not active")
    if not hasattr(mp, "ModelPatcherDynamic"):
        raise RuntimeError("Installed ComfyUI lacks ModelPatcherDynamic")
    devices = [d.index for d in mm.get_all_torch_devices() if d.type == "cuda"]
    if not devices or any(d is None for d in devices):
        raise RuntimeError("Could not determine native CUDA devices")
    headroom = int(getattr(args, "vram_headroom", 0) * 1024 ** 3)
    try:
        initialized = control.init_devices((d, headroom) for d in devices)
    except TypeError:
        # Same compatibility path as upstream main.py for AIMDO 0.4.9.
        initialized = control.init_devices(iter(devices))
    if not initialized:
        raise RuntimeError("Native AIMDO init_devices did not succeed")
    mp.CoreModelPatcher = mp.ModelPatcherDynamic
    memory.aimdo_enabled = True
    return {"torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(), "allocator": torch.cuda.get_allocator_backend(),
            "comfy_root": str(comfy_root), "model_management": str(mm.__file__),
            "aimdo_enabled": bool(memory.aimdo_enabled),
            "core_patcher": mp.CoreModelPatcher.__name__}


def worker(args):
    result = {"suite": args.suite, "allocator": args.allocator, "status": "failed"}
    try:
        result["environment"] = bootstrap(args.comfy_root, args.allocator)
        from strata_kitchen.comfy.headless import run_suite
        result["result"] = run_suite(args.suite, args.cycles)
        result["status"] = result["result"]["status"]
    except Exception as exc:
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        write_json(args.result_file, result)
    return 0 if result["status"] == "passed" else 1


def driver(args):
    build = ROOT / ".build"
    build.mkdir(exist_ok=True)
    marker = build / "extension-path.txt"
    if not marker.is_file():
        raise RuntimeError("Build the Phase 1 CUDA extension first: python -m strata_kitchen.build")
    library = Path(marker.read_text(encoding="utf-8").strip())
    if not library.is_absolute() or not library.is_file():
        raise RuntimeError("Extension marker is invalid; rebuild from this checkout")
    directory = build / ("comfy-qualification-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    directory.mkdir()
    summary = {"status": "running", "comfy_root": str(args.comfy_root),
               "extension": str(library), "stages": []}
    allocators = ("native", "cudaMallocAsync") if args.allocator == "both" else (args.allocator,)
    suites = SUITES if args.suite == "all" else (args.suite,)
    try:
        for allocator in allocators:
            for suite in suites:
                name = f"{allocator}-{suite}"
                result_file = directory / (name + ".json")
                logfile = directory / (name + ".log")
                env = os.environ.copy()
                env.pop("PYTORCH_ALLOC_CONF", None)
                env["PYTORCH_CUDA_ALLOC_CONF"] = "backend:" + allocator
                print(f"[headless] {name}: {logfile}", flush=True)
                command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                           "--comfy-root", str(args.comfy_root), "--allocator", allocator,
                           "--suite", suite, "--cycles", str(args.cycles),
                           "--result-file", str(result_file)]
                with logfile.open("w", encoding="utf-8") as log:
                    process = subprocess.run(command, env=env, cwd=ROOT, stdout=log,
                                             stderr=subprocess.STDOUT, check=False)
                stage = {"name": name, "returncode": process.returncode,
                         "log": logfile.name, "report": result_file.name}
                if result_file.is_file():
                    try:
                        stage["status"] = json.loads(result_file.read_text())["status"]
                    except (ValueError, KeyError):
                        stage["status"] = "invalid_report"
                else:
                    stage["status"] = "no_report"
                summary["stages"].append(stage)
                write_json(directory / "summary.json", summary)
                print(f"[headless] {name}: {stage['status']} (exit {process.returncode})", flush=True)
                if process.returncode:
                    print(logfile.read_text(encoding="utf-8", errors="replace")[-6000:], file=sys.stderr)
        summary["status"] = ("passed" if all(s["returncode"] == 0 and s["status"] == "passed"
                                              for s in summary["stages"]) else "not_passed")
        return 0 if summary["status"] == "passed" else 1
    except BaseException:
        summary["status"] = "interrupted_or_failed"
        raise
    finally:
        write_json(directory / "summary.json", summary)
        print(f"[headless] report: {directory / 'summary.json'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--comfy-root", type=Path, required=True)
    p.add_argument("--allocator", choices=("both", "native", "cudaMallocAsync"), default="both")
    p.add_argument("--suite", choices=("all", *SUITES), default="all")
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--result-file", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    args.comfy_root = args.comfy_root.expanduser().resolve()
    if not (args.comfy_root / "comfy" / "model_management.py").is_file():
        p.error("--comfy-root must be a ComfyUI checkout")
    if not 1 <= args.cycles <= 10:
        p.error("--cycles must be between 1 and 10")
    if args.worker:
        if args.result_file is None or args.allocator == "both" or args.suite == "all":
            p.error("invalid worker arguments")
        return worker(args)
    return driver(args)


if __name__ == "__main__":
    sys.exit(main())
