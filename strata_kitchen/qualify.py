"""Explicit Phase 1 developer qualification. No packages or ComfyUI files modified."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def qualify(cpu_only=False):
    root = Path(__file__).resolve().parent.parent
    if not (root / "tests").is_dir():
        raise RuntimeError("Run qualification from a source checkout containing tests")
    build = root / ".build"
    build.mkdir(exist_ok=True)
    directory = build / ("qualification-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    directory.mkdir()
    report = {"status": "running", "cpu_only": cpu_only, "python": sys.version,
              "platform": platform.platform(), "steps": []}
    summary = directory / "summary.json"

    def save():
        summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def run(name, args, env):
        logfile = directory / (name + ".log")
        started = time.monotonic()
        print(f"[qualification] {name}: {logfile}", flush=True)
        with logfile.open("w", encoding="utf-8") as log:
            process = subprocess.run([sys.executable, *args], cwd=root, env=env,
                                     stdout=log, stderr=subprocess.STDOUT, check=False)
        report["steps"].append({"name": name, "returncode": process.returncode,
                                "seconds": round(time.monotonic() - started, 3),
                                "log": logfile.name})
        save()
        if process.returncode:
            print(logfile.read_text(encoding="utf-8", errors="replace")[-12000:], file=sys.stderr)
            raise RuntimeError(f"{name} failed; see {logfile}")

    env = os.environ.copy()
    # Avoid accidentally using an older externally supplied extension.
    env.pop("STRATA_KITCHEN_EXTENSION", None)
    env.pop("STRATA_KITCHEN_EXPECT_ALLOCATOR", None)
    try:
        save()
        run("cpu-tests", ["-m", "pytest", "-q", "-m", "not cuda"], env)
        if not cpu_only:
            run("build", ["-m", "strata_kitchen.build", "--build-dir", str(build)], env)
            library = Path((build / "extension-path.txt").read_text().strip()).resolve(strict=True)
            if not library.is_file():
                raise RuntimeError("Build marker did not identify a library")
            env["STRATA_KITCHEN_EXTENSION"] = str(library)
            for allocator in ("native", "cudaMallocAsync"):
                child = env.copy()
                child.pop("PYTORCH_ALLOC_CONF", None)
                child["PYTORCH_CUDA_ALLOC_CONF"] = "backend:" + allocator
                child["STRATA_KITCHEN_EXPECT_ALLOCATOR"] = allocator
                run(f"{allocator}-gpu-tests", ["-m", "pytest", "-q", "-m", "cuda", "--require-cuda"], child)
                for name in ("moe_combine", "gdn_step"):
                    run(f"{allocator}-{name}", ["-m", f"benchmarks.bench_{name}"], child)
        report["status"] = "cpu_passed_gpu_not_run" if cpu_only else "passed"
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        report["status"] = "failed"
        report["error"] = str(exc) or type(exc).__name__
        print(report["error"], file=sys.stderr)
        return 1
    finally:
        save()
        print(f"[qualification] report: {summary}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true", help="Run only reference tests")
    sys.exit(qualify(parser.parse_args().cpu_only))
