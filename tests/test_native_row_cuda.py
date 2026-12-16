import pytest
import torch

@pytest.mark.parametrize("n",[1,5,17])
def test_fixed_row_arithmetic(cuda_extension,n):
    dev="cuda"
    a=torch.randn(n,2048,device=dev)
    w=torch.randn(64,2048,device=dev)
    o=torch.empty(n,64,device=dev)
    torch.ops.strata_kitchen.strata_f32_out(w,a,o)
    for i in range(n):
        ref=torch.empty(1,64,device=dev)
        torch.ops.strata_kitchen.strata_f32_out(w,a[i:i+1],ref)
        assert torch.equal(o[i:i+1],ref)
    nw=torch.randn(1,2048,device=dev)
    z=torch.empty_like(a)
    torch.ops.strata_kitchen.strata_row_rms_out(a,nw,z,1e-6)
    for i in range(n):
        ref=torch.empty_like(a[i:i+1])
        torch.ops.strata_kitchen.strata_row_rms_out(a[i:i+1],nw,ref,1e-6)
        assert torch.equal(z[i:i+1],ref)
    torch.testing.assert_close(z,a*torch.rsqrt(a.square().mean(-1,keepdim=True)+1e-6)*nw,rtol=2e-5,atol=2e-6)
