import json
import os
import sys
from pathlib import Path

import pytest

from strata_kitchen.comfy import qualification as q


def test_report_checkpoints_replace_same_file(tmp_path):
    path = tmp_path / "report.json"
    q._write_report(path, {"status": "running"})
    q._write_report(path, {"status": "passed", "stages": []})
    assert json.loads(path.read_text())["status"] == "passed"
    assert list(tmp_path.iterdir()) == [path]


def test_worker_environment_is_local(monkeypatch):
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "backend:native")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "backend:native")
    env = q._environment("cudaMallocAsync", Path("/example.so"))
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "backend:cudaMallocAsync"
    assert "PYTORCH_ALLOC_CONF" not in env
    assert env["STRATA_KITCHEN_EXPECT_ALLOCATOR"] == "cudaMallocAsync"
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "backend:native"


@pytest.mark.parametrize("statuses,expected", [
    (["passed", "passed"], "passed"),
    (["passed", "inconclusive"], "inconclusive"),
    (["failed", "inconclusive"], "failed"),
    ([], "inconclusive"),
])
def test_overall_does_not_hide_inconclusive_or_failed(statuses, expected):
    assert q._overall([{"status": s} for s in statuses]) == expected


def test_child_collects_both_streams():
    report = q._child(["-c", "import sys; print('out'); print('err', file=sys.stderr)"],
                      os.environ.copy(), lambda: None, timeout=10)
    assert report["returncode"] == 0
    assert report["stdout"]["text"].strip() == "out"
    assert report["stderr"]["text"].strip() == "err"


def test_child_timeout():
    report = q._child(["-c", "import time; time.sleep(30)"], os.environ.copy(),
                      lambda: None, timeout=0.2)
    assert report["timed_out"]
    assert report["returncode"] != 0


def test_child_cancellation_propagates():
    class Cancel(BaseException):
        pass
    def cancel():
        raise Cancel()
    with pytest.raises(Cancel):
        q._child(["-c", "import time; time.sleep(30)"], os.environ.copy(),
                 cancel, timeout=10)


def test_benchmark_rejects_wrong_allocator(monkeypatch):
    monkeypatch.setattr(q, "_child", lambda *a, **kw: {
        "returncode": 0, "timed_out": False, "stdout": {
            "text": json.dumps({"allocator": "native", "results": [1]})}, "stderr": {}})
    report = q._benchmark("moe_combine", "cudaMallocAsync", "/example.so", 10, 1, lambda: None)
    assert report["status"] == "failed"


@pytest.mark.parametrize("profile,mode,count", [
    ("packed_phase3", "both_standalone", 7), ("packed_phase3", "active_only", 5),
    ("baseline", "both_standalone", 11), ("baseline", "active_only", 8),
    ("routed_phase4", "both_standalone", 7), ("routed_phase4", "active_only", 5),
    ("q81_phase5", "both_standalone", 7), ("q81_phase5", "active_only", 5),
    ("full", "both_standalone", 29), ("full", "active_only", 20),
])
def test_profile_stage_counts(profile, mode, count):
    assert q.stage_count(profile, mode) == count
