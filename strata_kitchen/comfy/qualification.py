"""One-file, explicit ComfyUI diagnostic. Never starts a second AIMDO runtime."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
import xml.etree.ElementTree as ET

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
MIN_CHILD_FREE = 2 * 1024 ** 3
MAX_LOG = 256 * 1024
CHILD_TIMEOUT = 600


def _now():
    return datetime.now(timezone.utc).isoformat()


def _write_report(path, report):
    # Atomic checkpoints to the same filename, including failure/cancellation.
    fd, temporary = tempfile.mkstemp(prefix=".qualification-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _read_log(stream, limit=MAX_LOG):
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    stream.seek(max(0, size - limit))
    return {"text": stream.read().decode("utf-8", errors="replace"),
            "bytes": size, "truncated": size > limit}


def _child(args, env, check_interrupt, *, timeout=CHILD_TIMEOUT):
    # File-backed output avoids deadlocking a verbose child on a full pipe.
    # No shell, no inherited stdin, no changes to parent environment.
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        child = subprocess.Popen([sys.executable, *args], cwd=ROOT, env=env,
                                 stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr)
        start = time.monotonic()
        timed_out = False
        try:
            while child.poll() is None:
                check_interrupt()
                if time.monotonic() - start >= timeout:
                    timed_out = True
                    break
                time.sleep(0.1)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        return {"returncode": child.returncode, "timed_out": timed_out,
                "stdout": _read_log(stdout), "stderr": _read_log(stderr)}


def _environment(allocator=None, library=None):
    env = os.environ.copy()
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    # Explicit worker-only allocator choice. Do not change running ComfyUI.
    if allocator is not None:
        env.pop("PYTORCH_ALLOC_CONF", None)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "backend:" + allocator
        env["STRATA_KITCHEN_EXPECT_ALLOCATOR"] = allocator
    else:
        env.pop("STRATA_KITCHEN_EXPECT_ALLOCATOR", None)
    if library is not None:
        env["STRATA_KITCHEN_EXTENSION"] = str(library)
    else:
        env.pop("STRATA_KITCHEN_EXTENSION", None)
    return env


def _pytest(allocator, library, check_interrupt, paths=()):
    with tempfile.TemporaryDirectory(prefix="strata-test-") as tmp:
        xml = Path(tmp) / "tests.xml"
        args = ["-m", "pytest", "-q", "-m", "cuda" if allocator else "not cuda",
                "--junitxml", str(xml)]
        if allocator:
            args.append("--require-cuda")
        args.extend(paths)
        data = _child(args, _environment(allocator, library), check_interrupt)
        counts = None
        if xml.is_file():
            root = ET.parse(xml).getroot()
            suites = list(root.iter("testsuite"))
            counts = {key: sum(int(s.attrib.get(key, 0)) for s in suites)
                      for key in ("tests", "failures", "errors", "skipped")}
        data["counts"] = counts
        if data["returncode"] or data["timed_out"]:
            status = "failed"
        elif not counts or counts["tests"] < 1 or counts["skipped"]:
            status = "inconclusive"
        elif counts["failures"] or counts["errors"]:
            status = "failed"
        else:
            status = "passed"
        return {"status": status, **data}


def _benchmark(name, allocator, library, iterations, repeats, check_interrupt):
    data = _child(["-m", "benchmarks.bench_" + name, "--extension", str(library),
                   "--iterations", str(iterations), "--repeats", str(repeats)],
                  _environment(allocator, library), check_interrupt)
    if data["returncode"] or data["timed_out"]:
        return {"status": "failed", **data}
    try:
        result = json.loads(data["stdout"]["text"])
        if result["allocator"] != allocator or not result["results"]:
            raise ValueError("Unexpected allocator or empty benchmark")
    except (KeyError, ValueError, TypeError) as exc:
        return {"status": "failed", "error": str(exc), **data}
    return {"status": "passed", "benchmark": result, **data}


def _revision(root):
    try:
        result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=5, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _library():
    marker = ROOT / ".build" / "extension-path.txt"
    library = Path(marker.read_text(encoding="utf-8").strip()).resolve(strict=True)
    if not library.is_file() or not library.is_relative_to((ROOT / ".build").resolve()):
        raise RuntimeError("Extension marker must identify a local .build library; rebuild in this checkout")
    digest = hashlib.sha256()
    with library.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return library, digest.hexdigest()


def _memory(torch, device, mm):
    free, total = torch.cuda.mem_get_info(device)
    return {"driver_free_bytes": int(free), "driver_total_bytes": int(total),
            "torch_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "torch_reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "loaded_model_count": len(mm.loaded_models()),
            "pending_vbar_casts": len(mm.PENDING_VBAR_CASTS)
            if isinstance(getattr(mm, "PENDING_VBAR_CASTS", None), dict) else None}


def _overall(stages):
    if any(s["status"] == "failed" for s in stages):
        return "failed"
    if stages and all(s["status"] == "passed" for s in stages):
        return "passed"
    return "inconclusive"


def stage_count(profile, allocator_mode):
    if profile not in ("q81_phase5", "routed_phase4", "packed_phase3", "baseline", "full"):
        raise ValueError("Invalid qualification profile")
    if allocator_mode not in ("both_standalone", "active_only"):
        raise ValueError("Invalid allocator mode")
    n = 2 if allocator_mode == "both_standalone" else 1
    return (1 + (4 + 3*n if profile in ("baseline", "full") else 0)
            + (2 + 2*n if profile in ("packed_phase3", "full") else 0)
            + (2 + 2*n if profile in ("routed_phase4", "full") else 0)
            + (2 + 2*n if profile in ("q81_phase5", "full") else 0))


def run_report(output_dir, *, cycles=3, iterations=200, repeats=5,
               allocator_mode="both_standalone", profile="q81_phase5", progress=None):
    """Run existing qualification against this process and isolated Torch workers.

    No real checkpoint is loaded; native admission may evict idle models.
    No allocator changes, global cache resets, or secondary AIMDO initialization.
    A partial report is retained on interruption and unexpected failures.
    """
    import torch
    import comfy.model_management as mm
    import comfy.memory_management as memory
    import comfy.model_patcher as mp

    if not 1 <= cycles <= 10 or not 10 <= iterations <= 2000 or not 1 <= repeats <= 10:
        raise ValueError("Invalid qualification settings")
    total_stages = stage_count(profile, allocator_mode)
    packed = profile in ("packed_phase3", "full")
    baseline = profile in ("baseline", "full")
    routed = profile in ("routed_phase4", "full")
    q81 = profile in ("q81_phase5", "full")

    directory = Path(output_dir) / "strata-kitchen"
    directory.mkdir(parents=True, exist_ok=True)
    filename = "qualification-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8] + ".json"
    path = directory / filename
    report = {"schema": "strata-kitchen-qualification-v4", "status": "running",
              "started_utc": _now(), "settings": {"cycles": cycles, "iterations": iterations,
              "repeats": repeats, "allocator_mode": allocator_mode, "profile": profile},
              "scope": {"native": "actual running ComfyUI, active allocator only",
                        "standalone": "isolated Torch workers; no second AIMDO initialization",
                        "limitations": "synthetic operators and memory tests, not LLM throughput or concurrent/forced-pressure qualification",
                        "packed": "Q4_K/IQ4_XS/IQ3_S byte-exact storage, fused same-bank GEMV and native packed lease",
                        "routed": "Strata-style compact grouped expert FP32 activation control implementation, not upstream Q8_1",
                        "q81": "Q8_1 activation ABI, DP4A grouped expert layer; not upstream bitwise dot parity"},
              "environment": {"python": sys.version, "platform": platform.platform(),
                              "torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
                              "comfy_commit": _revision(Path(mm.__file__).resolve().parents[1]),
                              "strata_commit": _revision(ROOT),
                              "comfy_kitchen": _package_version("comfy-kitchen"),
                              "comfy_aimdo": _package_version("comfy-aimdo")},
              "stages": []}
    _write_report(path, report)
    log.warning("[Strata Kitchen] report: %s", path)
    check = mm.throw_exception_if_processing_interrupted

    def save():
        _write_report(path, report)

    def stage(name, fn):
        check()
        item = {"name": name, "status": "running", "started_utc": _now()}
        report["stages"].append(item)
        save()
        started = time.monotonic()
        log.info("[Strata Kitchen] %s", name)
        try:
            result = fn()
            item.update(result)
        except Exception as exc:
            item.update(status="failed", error=str(exc), traceback=traceback.format_exc())
            log.exception("[Strata Kitchen] %s failed", name)
        except BaseException:
            item.update(status="interrupted", traceback=traceback.format_exc())
            raise
        finally:
            item["seconds"] = round(time.monotonic() - started, 4)
            save()
            if progress is not None:
                progress(len(report["stages"]), total_stages)
        return item["status"]

    try:
        device = torch.device(mm.get_torch_device())
        if device.type != "cuda" or torch.cuda.get_device_capability(device) != (8, 9):
            raise RuntimeError("Qualification requires SM89 CUDA")
        active = torch.cuda.get_allocator_backend()
        if active not in ("native", "cudaMallocAsync"):
            raise RuntimeError("Unsupported active allocator: " + active)
        allocators = ("native", "cudaMallocAsync") if allocator_mode == "both_standalone" else (active,)
        report["environment"].update(gpu=torch.cuda.get_device_name(device), device=str(device),
                                     visible_cuda_devices=torch.cuda.device_count(), allocator=active,
                                     aimdo_enabled=bool(memory.aimdo_enabled),
                                     core_patcher=mp.CoreModelPatcher.__name__)
        with torch.cuda.device(device):
            report["before"] = _memory(torch, device, mm)
            library, digest = _library()
            report["environment"].update(extension=str(library), extension_sha256=digest)
            save()

            def preflight():
                from ..ops import load_extension
                load_extension(library)
                if not memory.aimdo_enabled or mp.CoreModelPatcher is not mp.ModelPatcherDynamic:
                    return {"status": "inconclusive", "reason": "Running ComfyUI does not have native AIMDO dynamic patcher enabled"}
                if getattr(mm, "PENDING_VBAR_CASTS", {}):
                    return {"status": "inconclusive", "reason": "Unreleased native casts already present; run on an idle workflow"}
                return {"status": "passed"}

            native_ready = stage("runtime_preflight", preflight) == "passed"
            baseline_cpu = ("tests/test_ops.py", "tests/test_gdn.py", "tests/test_native_lease.py",
                            "tests/test_headless_runner.py", "tests/test_qualification_report.py")
            baseline_cuda = ("tests/test_cuda.py", "tests/test_gdn_cuda.py")
            cpu_ready = (stage("cpu_tests", lambda: _pytest(None, None, check, baseline_cpu)) == "passed") if baseline else False
            packed_cpu_ready = (stage("packed_cpu_tests", lambda: _pytest(None, None, check, ("tests/test_packed.py",))) == "passed") if packed else False

            def child_guard(fn):
                if torch.cuda.device_count() != 1:
                    return {"status": "inconclusive", "reason": "Standalone worker GPU selection is only qualified with one visible GPU"}
                free, _ = torch.cuda.mem_get_info(device)
                if free < MIN_CHILD_FREE:
                    return {"status": "inconclusive", "reason": "Less than 2 GiB driver free VRAM; run with other models unloaded",
                            "driver_free_bytes": int(free)}
                return fn()

            # Qualify plain Torch kernels first. The live CUDA context is not
            # used for these tests; a child failure cannot poison it.
            if baseline:
                gpu_ready = {}
                for allocator in allocators:
                    gpu_ready[allocator] = stage(allocator + "_gpu_tests",
                          lambda a=allocator: child_guard(lambda: _pytest(a, library, check, baseline_cuda))) == "passed"
                    for name in ("moe_combine", "gdn_step"):
                        stage(allocator + "_benchmark_" + name,
                              lambda a=allocator, n=name: child_guard(
                                  lambda: _benchmark(n, a, library, iterations, repeats, check))
                              if gpu_ready[a] else {"status": "inconclusive",
                                  "reason": "Standalone CUDA correctness tests did not pass"})

                # Real native cast and writable-state paths on the execution
                # thread, using the existing server's AIMDO and active allocator.
                # After an in-process native failure, stop other native tests.
                for suite in ("weights", "leases", "state"):
                    def native(s=suite):
                        from .headless import run_suite
                        before = _memory(torch, device, mm)
                        result = run_suite(s, cycles)
                        after = _memory(torch, device, mm)
                        return {**result, "allocator": active,
                                "process": "running_comfyui", "before": before, "after": after}
                    if native_ready and cpu_ready and gpu_ready.get(active, False):
                        native_ready = stage("live_" + suite, native) == "passed"
                    else:
                        native_ready = False
                        stage("live_" + suite, lambda: {"status": "inconclusive",
                              "reason": "Preflight, CPU, active CUDA tests or earlier live native stage did not pass"})
            if packed:
                packed_gpu_ready = {}
                for allocator in allocators:
                    packed_gpu_ready[allocator] = stage(
                        allocator + "_packed_cuda_tests",
                        lambda a=allocator: child_guard(
                            lambda: _pytest(a, library, check, ("tests/test_packed_cuda.py",)))) == "passed"
                    stage(allocator + "_benchmark_packed",
                          lambda a=allocator: child_guard(
                              lambda: _benchmark("packed", a, library, iterations, repeats, check))
                          if packed_cpu_ready and packed_gpu_ready[a] else {"status": "inconclusive",
                              "reason": "Packed CPU or CUDA correctness tests did not pass"})
                def native_packed():
                    from .packed_probe import run_packed_probe
                    before = _memory(torch, device, mm)
                    result = run_packed_probe(cycles)
                    after = _memory(torch, device, mm)
                    return {**result, "allocator": active, "process": "running_comfyui",
                            "before": before, "after": after}
                if native_ready and packed_cpu_ready and packed_gpu_ready.get(active, False):
                    native_ready = stage("live_packed_bank", native_packed) == "passed"
                else:
                    native_ready = False
                    stage("live_packed_bank", lambda: {"status": "inconclusive",
                          "reason": "Preflight, packed correctness, or earlier live native stage did not pass"})
            if routed:
                routed_cpu_ready = stage("routed_cpu_tests", lambda: _pytest(
                    None, None, check, ("tests/test_routed.py", "tests/test_qualification_report.py"))) == "passed"
                routed_gpu_ready = {}
                for allocator in allocators:
                    routed_gpu_ready[allocator] = stage(
                        allocator + "_routed_cuda_tests",
                        lambda a=allocator: child_guard(
                            lambda: _pytest(a, library, check, ("tests/test_routed_cuda.py",)))) == "passed"
                    stage(allocator + "_benchmark_routed",
                          lambda a=allocator: child_guard(
                              lambda: _benchmark("routed", a, library, iterations, repeats, check))
                          if routed_cpu_ready and routed_gpu_ready[a] else {"status": "inconclusive",
                              "reason": "Routed CPU or CUDA correctness tests did not pass"})
                def native_routed():
                    from .routed_probe import run_routed_probe
                    before = _memory(torch, device, mm)
                    result = run_routed_probe(cycles)
                    after = _memory(torch, device, mm)
                    return {**result, "allocator": active, "process": "running_comfyui",
                            "before": before, "after": after}
                if native_ready and routed_cpu_ready and routed_gpu_ready.get(active, False):
                    native_ready = stage("live_routed_bank", native_routed) == "passed"
                else:
                    native_ready = False
                    stage("live_routed_bank", lambda: {"status": "inconclusive",
                          "reason": "Preflight, routed correctness, or earlier live native stage did not pass"})
            if q81:
                q81_cpu_ready = stage("q81_cpu_tests", lambda: _pytest(
                    None, None, check, ("tests/test_q81.py", "tests/test_qualification_report.py"))) == "passed"
                q81_gpu_ready = {}
                for allocator in allocators:
                    q81_gpu_ready[allocator] = stage(
                        allocator + "_q81_cuda_tests",
                        lambda a=allocator: child_guard(
                            lambda: _pytest(a, library, check, ("tests/test_q81_cuda.py",)))) == "passed"
                    stage(allocator + "_benchmark_q81",
                          lambda a=allocator: child_guard(
                              lambda: _benchmark("q81", a, library, iterations, repeats, check))
                          if q81_cpu_ready and q81_gpu_ready[a] else {"status": "inconclusive",
                              "reason": "Q8_1 CPU or CUDA correctness tests did not pass"})
                def native_q81():
                    from .q81_probe import run_q81_probe
                    before = _memory(torch, device, mm)
                    result = run_q81_probe(cycles)
                    after = _memory(torch, device, mm)
                    return {**result, "allocator": active, "process": "running_comfyui",
                            "before": before, "after": after}
                if native_ready and q81_cpu_ready and q81_gpu_ready.get(active, False):
                    stage("live_q81_bank", native_q81)
                else:
                    stage("live_q81_bank", lambda: {"status": "inconclusive",
                          "reason": "Preflight, Q8_1 correctness, or earlier live native stage did not pass"})
            report["after"] = _memory(torch, device, mm)
        report["status"] = _overall(report["stages"]) if len(report["stages"]) == total_stages else "inconclusive"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()
        log.exception("[Strata Kitchen] qualification failed")
    except BaseException:
        report["status"] = "interrupted"
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        report["finished_utc"] = _now()
        save()
        log.warning("[Strata Kitchen] %s — upload %s", report["status"], path)
    return path, report
