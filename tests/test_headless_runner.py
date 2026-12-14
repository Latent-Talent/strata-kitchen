"""CPU-only runner tests: no ComfyUI, Torch CUDA or real subprocesses."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def runner(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "scripts" / "qualify_comfy.py"
    spec = importlib.util.spec_from_file_location("qualify_comfy_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    build = tmp_path / ".build"
    build.mkdir()
    library = build / "fake.so"
    library.touch()
    (build / "extension-path.txt").write_text(str(library))
    return mod


@pytest.mark.parametrize("failure", [None, "native-leases", "cudaMallocAsync-state"])
def test_driver_reports_all_workers(runner, monkeypatch, failure):
    calls = []
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "backend:native")

    def fake_run(command, *, env, cwd, stdout, stderr, check):
        allocator = command[command.index("--allocator") + 1]
        suite = command[command.index("--suite") + 1]
        name = f"{allocator}-{suite}"
        calls.append(name)
        assert env["PYTORCH_CUDA_ALLOC_CONF"] == f"backend:{allocator}"
        assert "PYTORCH_ALLOC_CONF" not in env
        assert cwd == runner.ROOT
        result_file = Path(command[command.index("--result-file") + 1])
        if name != failure:
            runner.write_json(result_file, {"status": "passed"})
        return SimpleNamespace(returncode=1 if name == failure else 0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    args = SimpleNamespace(comfy_root=runner.ROOT, allocator="both", suite="all", cycles=3)
    rc = runner.driver(args)
    assert len(calls) == 6
    summary = json.loads(next((runner.ROOT / ".build").glob("comfy-qualification-*/summary.json")).read_text())
    assert len(summary["stages"]) == 6
    assert rc == int(failure is not None)
    assert summary["status"] == ("not_passed" if failure else "passed")
    if failure:
        failed = next(s for s in summary["stages"] if s["name"] == failure)
        assert failed["status"] == "no_report"


def test_missing_extension_rejected(runner):
    (runner.ROOT / ".build" / "extension-path.txt").unlink()
    args = SimpleNamespace(comfy_root=runner.ROOT, allocator="both", suite="all", cycles=3)
    with pytest.raises(RuntimeError, match="Build the Phase 1"):
        runner.driver(args)
