import pytest
import torch

from strata_kitchen.packed import BLOCK_BYTES, PackedSpec, dequantize, synthetic

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("fmt", BLOCK_BYTES)
@pytest.mark.parametrize("shape", [(3, 512), (128, 2048), (512, 2048)])
def test_gpu_decode_and_matvec(cuda_extension, fmt, shape):
    spec = PackedSpec(fmt, *shape)
    raw = synthetic(spec, 42)
    expected = dequantize(raw, spec)
    device = cuda_extension
    gpu = raw.to(device)
    actual = dequantize(gpu, spec)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    x = torch.linspace(-0.5, 0.5, shape[1], dtype=torch.float32)
    result = actual @ x.to(device)
    # Cancellation-sensitive reductions: compare error to a magnitude bound.
    ref = expected.double() @ x.double()
    bound = expected.double().abs() @ x.double().abs()
    assert torch.all((result.cpu().double() - ref).abs() <= 2e-5 * bound + 1e-5)
    assert torch.equal(gpu.cpu(), raw)


@pytest.mark.parametrize("fmt", BLOCK_BYTES)
@pytest.mark.parametrize("shape,tokens", [((3,256),1),((129,512),4),((512,2048),1),((2048,512),16)])
def test_fused_packed(cuda_extension, fmt, shape, tokens):
    from strata_kitchen.packed import packed_gemv_out
    spec = PackedSpec(fmt, *shape)
    raw = synthetic(spec, 43)
    dense = dequantize(raw, spec)
    g = torch.Generator().manual_seed(55)
    x = torch.randn(tokens, spec.cols, generator=g)
    ref = x.double() @ dense.double().t()
    bound = x.double().abs() @ dense.double().abs().t()
    device = cuda_extension
    gpu, a = raw.to(device), x.to(device)
    out = torch.empty(tokens, spec.rows, device=device)
    assert packed_gemv_out(gpu, spec, a, out) is out
    assert torch.all((out.cpu().double() - ref).abs() <= 2e-5 * bound + 1e-5)
    assert torch.equal(gpu.cpu(), raw)
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    for _ in range(20):
        packed_gemv_out(gpu, spec, a, out)
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_allocated(device) == before


def test_fused_packed_stream_and_graph(cuda_extension):
    from strata_kitchen.packed import packed_gemv_out
    device = cuda_extension
    spec = PackedSpec("IQ3_S", 37, 512)
    raw = synthetic(spec, 44).to(device)
    dense = dequantize(raw, spec)
    x = torch.randn(4, spec.cols, device=device)
    out = torch.empty(4, spec.rows, device=device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        packed_gemv_out(raw, spec, x, out)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=stream):
            torch.ops.strata_kitchen.packed_gemv_out(raw, x, out, 2)
        for factor in (0.5, -2.0):
            x.mul_(factor)
            graph.replay()
            ref = x.double() @ dense.double().t()
            bound = x.double().abs() @ dense.double().abs().t()
            assert torch.all((out.double() - ref).abs() <= 2e-5*bound + 1e-5)
    finally:
        torch.cuda.synchronize(device)
        graph.reset()


def test_fused_direct_validation(cuda_extension):
    spec = PackedSpec("Q4_K", 2, 256)
    raw = synthetic(spec).to(cuda_extension)
    x = torch.ones(1,256,device=cuda_extension)
    out = torch.zeros(1,2,device=cuda_extension)
    op = torch.ops.strata_kitchen.packed_gemv_out
    with pytest.raises(RuntimeError, match="format"):
        op(raw,x,out,3)
    with pytest.raises(RuntimeError, match="geometry"):
        op(raw,x,out[:,:1],0)
    with pytest.raises(RuntimeError, match="overlaps"):
        op(raw,x,x[:,:2],0)
    assert torch.count_nonzero(out).item() == 0
