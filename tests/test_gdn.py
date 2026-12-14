import pytest
import torch

from strata_kitchen import gdn_step_out


def inputs(hk=2, hv=4, device="cpu"):
    g = torch.Generator(device=device).manual_seed(71)
    def rand(*shape):
        return torch.randn(shape, generator=g, device=device)
    return (rand(128, hv, 128) * 0.1,
            torch.nn.functional.normalize(rand(hk, 128)),
            torch.nn.functional.normalize(rand(hk, 128)),
            rand(hv, 128), -rand(hv).abs(), rand(hv).sigmoid(),
            torch.empty((hv, 128), device=device))


def reference(state, q, k, v, gate, beta, pairing):
    # Independent per-head matrix formulation in double precision.
    hv, hk = v.shape[0], q.shape[0]
    expected = state.double().clone()
    result = torch.empty_like(v, dtype=torch.float64)
    for h in range(hv):
        j = h // (hv // hk) if pairing == "grouped" else h % hk
        m = expected[:, h, :] * gate[h].double().exp()
        kh, qh = k[j].double(), q[j].double()
        residual = (v[h].double() - kh @ m) * beta[h].double()
        m = m + torch.outer(kh, residual)
        expected[:, h, :] = m
        result[h] = (qh @ m) / (128 ** 0.5)
    return expected, result


@pytest.mark.parametrize("heads", [(1, 1), (2, 4), (3, 6)])
@pytest.mark.parametrize("pairing", ["grouped", "tiled"])
def test_gdn_reference(heads, pairing):
    state, q, k, v, gate, beta, out = inputs(*heads)
    for _ in range(3):
        expected, result = reference(state, q, k, v, gate, beta, pairing)
        assert gdn_step_out(state, q, k, v, gate, beta, out, pairing=pairing) is out
        torch.testing.assert_close(state, expected.float(), atol=2e-6, rtol=3e-6)
        torch.testing.assert_close(out, result.float(), atol=2e-6, rtol=3e-6)


def test_pairing_is_observable():
    state, q, k, v, gate, beta, out = inputs()
    grouped = state.clone()
    gdn_step_out(grouped, q, k, v, gate, beta, out, pairing="grouped")
    gdn_step_out(state, q, k, v, gate, beta, out, pairing="tiled")
    assert not torch.allclose(grouped[:, 1], state[:, 1])


def test_zero_beta_decay_only():
    state, q, k, v, gate, beta, out = inputs()
    expected = state * gate.exp()[None, :, None]
    beta.zero_()
    gdn_step_out(state, q, k, v, gate, beta, out, pairing="grouped")
    torch.testing.assert_close(state, expected)


@pytest.mark.parametrize("case", ["layout", "dtype", "grad", "heads", "alias", "state_alias", "pairing", "backend"])
def test_reject_before_mutation(case):
    state, q, k, v, gate, beta, out = inputs()
    pairing, backend = "grouped", "native"
    if case == "layout":
        state = state.transpose(0, 2)
    elif case == "dtype":
        q = q.half()
    elif case == "grad":
        v.requires_grad_()
    elif case == "heads":
        q = k = torch.zeros(3, 128)
    elif case == "alias":
        out = v
    elif case == "state_alias":
        out = state[0]
    elif case == "pairing":
        pairing = "guess"
    elif case == "backend":
        backend = "guess"
    before = state.clone()
    with pytest.raises(ValueError):
        gdn_step_out(state, q, k, v, gate, beta, out, pairing=pairing, backend=backend)
    assert torch.equal(state, before)


def test_strict_unavailable_does_not_mutate():
    state, q, k, v, gate, beta, out = inputs()
    before = state.clone()
    with pytest.raises(RuntimeError, match="not available"):
        gdn_step_out(state, q, k, v, gate, beta, out, pairing="grouped", backend="strata")
    assert torch.equal(state, before)
    gdn_step_out(state, q, k, v, gate, beta, out, pairing="grouped", backend="auto")
    assert not torch.equal(state, before)


@pytest.mark.parametrize("pairing", ["grouped", "tiled"])
def test_head_major_layout(pairing):
    state, q, k, v, gate, beta, out = inputs()
    expected, result = reference(state, q, k, v, gate, beta, pairing)
    head_major = state.transpose(0, 1).contiguous()
    gdn_step_out(head_major, q, k, v, gate, beta, out,
                 pairing=pairing, layout="head_major")
    torch.testing.assert_close(head_major, expected.transpose(0, 1).float(), atol=2e-6, rtol=3e-6)
    torch.testing.assert_close(out, result.float(), atol=2e-6, rtol=3e-6)


def test_layout_mismatch_and_unknown_rejected():
    state, q, k, v, gate, beta, out = inputs()
    for layout in ("head_major", "guess"):
        with pytest.raises(ValueError):
            gdn_step_out(state, q, k, v, gate, beta, out, pairing="grouped", layout=layout)
