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
