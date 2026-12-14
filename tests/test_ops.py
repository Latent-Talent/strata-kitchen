import pytest
import torch

from strata_kitchen import moe_combine_out


def make_inputs(t=3, k=8, h=33, device="cpu"):
    g = torch.Generator(device=device).manual_seed(42)
    p = torch.randn((t, k, h), device=device, generator=g)
    w = torch.randn((t, k), device=device, generator=g)
    s = torch.randn((t, h), device=device, generator=g)
    return p, w, s, torch.empty_like(s)


@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 8, 2048), (3, 15, 33), (8, 4, 257)])
@pytest.mark.parametrize("has_shared", [False, True])
def test_reference(shape, has_shared):
    p, w, s, out = make_inputs(*shape)
    shared = s if has_shared else None
    expected = (p.double() * w.double().unsqueeze(-1)).sum(1)
    if has_shared:
        expected += s.double()
    assert moe_combine_out(p, w, out, shared) is out
    torch.testing.assert_close(out, expected.float(), atol=3e-6, rtol=2e-6)


def test_auto_cpu_and_strict_error():
    p, w, s, out = make_inputs()
    expected = moe_combine_out(p, w, out, s).clone()
    torch.testing.assert_close(moe_combine_out(p, w, out, s, backend="auto"), expected)
    with pytest.raises(RuntimeError, match="not available"):
        moe_combine_out(p, w, out, s, backend="strata")


@pytest.mark.parametrize("case", ["dtype", "shape", "noncontiguous", "grad", "alias", "zero", "experts", "backend"])
def test_reject(case):
    p, w, s, out = make_inputs()
    backend = "native"
    if case == "dtype":
        w = w.half()
    elif case == "shape":
        out = out[:, :-1].contiguous()
    elif case == "noncontiguous":
        p = p.transpose(1, 2)
    elif case == "grad":
        p.requires_grad_()
    elif case == "alias":
        out = s
    elif case == "zero":
        p, w, s, out = make_inputs(t=0)
    elif case == "experts":
        p, w, s, out = make_inputs(k=16)
    elif case == "backend":
        backend = "invalid"
    with pytest.raises(ValueError):
        moe_combine_out(p, w, out, s, backend=backend)


def test_partial_storage_alias():
    p, w, _, _ = make_inputs(t=1, k=2, h=8)
    s = torch.empty(9)
    with pytest.raises(ValueError, match="overlap"):
        moe_combine_out(p, w, s[1:].view(1, 8), s[:8].view(1, 8))


def test_disjoint_storage_views():
    p, w, _, _ = make_inputs(t=1, k=2, h=8)
    storage = torch.ones(16)
    s, out = storage[:8].view(1, 8), storage[8:].view(1, 8)
    expected = (p * w[..., None]).sum(1) + s
    torch.testing.assert_close(moe_combine_out(p, w, out, s), expected)
