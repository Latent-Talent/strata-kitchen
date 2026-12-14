from types import SimpleNamespace
from contextlib import contextmanager

import pytest
import torch

from strata_kitchen.comfy.lease import leased_moe_combine


def fixture():
    events = []
    weight = torch.arange(24, dtype=torch.float32).view(6, 4)
    routing = torch.ones(2, 3)
    out = torch.empty(2, 4)
    bank = object()

    @contextmanager
    def cast(actual, **kwargs):
        assert actual is bank
        assert kwargs == dict(input=None, dtype=out.dtype, device=out.device,
                              bias_dtype=out.dtype, offloadable=True)
        events.append("enter")
        try:
            yield weight, None
        finally:
            events.append("exit")

    def reduce(parts, scores, output, *, backend):
        assert events == ["enter"] and backend == "strata"
        assert parts.data_ptr() == weight.data_ptr()
        assert output is out
        events.append("compute")
        output.copy_((parts * scores[..., None]).sum(1))
        return output

    return events, bank, routing, out, SimpleNamespace(CastBiasWeightContext=cast), reduce


def test_lease_wraps_kernel_and_returns_owned_output():
    events, bank, routing, out, ops, reduce = fixture()
    assert leased_moe_combine(bank, routing, out, ops=ops, reducer=reduce, backend="strata") is out
    assert events == ["enter", "compute", "exit"]
    torch.testing.assert_close(out, torch.tensor([[12., 15., 18., 21.], [48., 51., 54., 57.]]))


def test_lease_releases_on_compute_failure():
    events, bank, routing, out, ops, _ = fixture()

    def fail(*args, **kwargs):
        events.append("fail")
        raise RuntimeError("launch failed")

    with pytest.raises(RuntimeError, match="launch failed"):
        leased_moe_combine(bank, routing, out, ops=ops, reducer=fail, backend="strata")
    assert events == ["enter", "fail", "exit"]


def test_invalid_shape_does_not_acquire():
    events, bank, routing, out, ops, reduce = fixture()
    with pytest.raises(ValueError, match="routing"):
        leased_moe_combine(bank, routing[0], out, ops=ops, reducer=reduce)
    assert events == []


def test_wrong_bank_releases_without_compute():
    events, bank, routing, out, ops, reduce = fixture()
    with pytest.raises(ValueError, match="bank geometry"):
        leased_moe_combine(bank, routing, out[:, :3], ops=ops, reducer=reduce)
    assert events == ["enter", "exit"]


def test_missing_native_api_fails_closed():
    _, bank, routing, out, _, reduce = fixture()
    with pytest.raises(RuntimeError, match="CastBiasWeightContext"):
        leased_moe_combine(bank, routing, out, ops=SimpleNamespace(), reducer=reduce)
