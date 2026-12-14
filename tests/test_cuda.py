import pytest
import torch

from strata_kitchen import moe_combine_out

pytestmark = pytest.mark.cuda


def inputs(device, t=3, k=8, h=2048):
    g = torch.Generator(device=device).manual_seed(42)
    p = torch.randn((t, k, h), device=device, generator=g)
    w = torch.randn((t, k), device=device, generator=g)
    s = torch.randn((t, h), device=device, generator=g)
    return p, w, s, torch.empty_like(s)


@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 8, 2048), (4, 15, 33), (16, 8, 2048), (33, 4, 257)])
@pytest.mark.parametrize("with_shared", [False, True])
def test_cuda_parity(cuda_extension, shape, with_shared):
    p, w, s, out = inputs(cuda_extension, *shape)
    shared = s if with_shared else None
    ref = (p.double() * w.double().unsqueeze(-1)).sum(1)
    if shared is not None:
        ref += s.double()
    assert moe_combine_out(p, w, out, shared, backend="strata") is out
    torch.testing.assert_close(out, ref.float(), atol=5e-6, rtol=3e-6)


def test_direct_operator_rejects_alias_and_dtype(cuda_extension):
    p, w, s, out = inputs(cuda_extension)
    op = torch.ops.strata_kitchen.moe_combine_out
    with pytest.raises(RuntimeError, match="overlaps"):
        op(p, w, s, s)
    with pytest.raises(RuntimeError, match="FP32"):
        op(p.half(), w, s, out)
    with pytest.raises(RuntimeError, match="shape"):
        op(p, w[:, :1].contiguous(), s, out)


def test_nondefault_stream(cuda_extension):
    p, w, s, out = inputs(cuda_extension)
    stream = torch.cuda.Stream(device=cuda_extension)
    stream.wait_stream(torch.cuda.current_stream(cuda_extension))
    with torch.cuda.stream(stream):
        p.mul_(2)
        moe_combine_out(p, w, out, s, backend="strata")
        result = out.clone()
    torch.cuda.current_stream(cuda_extension).wait_stream(stream)
    expected = (p.double() * w.double().unsqueeze(-1)).sum(1) + s.double()
    torch.testing.assert_close(result, expected.float(), atol=8e-6, rtol=3e-6)


def test_no_live_tensor_growth(cuda_extension):
    p, w, s, out = inputs(cuda_extension)
    moe_combine_out(p, w, out, s, backend="strata")
    torch.cuda.synchronize(cuda_extension)
    before = torch.cuda.memory_allocated(cuda_extension)
    for _ in range(200):
        moe_combine_out(p, w, out, s, backend="strata")
    torch.cuda.synchronize(cuda_extension)
    assert torch.cuda.memory_allocated(cuda_extension) == before


def test_request_scoped_graph(cuda_extension):
    p, w, s, out = inputs(cuda_extension)
    stream = torch.cuda.Stream(device=cuda_extension)
    stream.wait_stream(torch.cuda.current_stream(cuda_extension))
    with torch.cuda.stream(stream):
        for _ in range(3):
            moe_combine_out(p, w, out, s, backend="strata")
    torch.cuda.current_stream(cuda_extension).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            # Capture the validated op; the Python wrapper is not replayed.
            torch.ops.strata_kitchen.moe_combine_out(p, w, s, out)
        for factor in (1., 2., -0.5):
            p.mul_(factor)
            graph.replay()
            ref = (p.double() * w.double().unsqueeze(-1)).sum(1) + s.double()
            torch.testing.assert_close(out, ref.float(), atol=8e-6, rtol=3e-6)
    finally:
        torch.cuda.synchronize(cuda_extension)
        graph.reset()
