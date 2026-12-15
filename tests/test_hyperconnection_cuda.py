import pytest
import torch
from strata_kitchen.comfy.qwen4_model import rms
pytestmark=pytest.mark.cuda

@pytest.mark.parametrize("n",[1,2,8,64,256])
def test_hc_ops(cuda_extension,n):
    d=cuda_extension
    h=torch.randn(n,4,2048,device=d)
    w=torch.randn(4,2048,device=d)
    g=torch.randn_like(h)
    y=torch.randn(n,2048,device=d)
    inj=torch.randn(n,260,device=d)[:,-4:]
    a=torch.empty_like(h);b=torch.empty_like(y);c=torch.empty_like(h)
    torch.ops.strata_kitchen.hc_norm_out(h,w,a,1e-6)
    torch.ops.strata_kitchen.hc_mix_out(a,g,b)
    torch.ops.strata_kitchen.hc_combine_out(h,y,inj,c)
    ref=rms(h,w,1e-6)
    torch.testing.assert_close(a,ref,rtol=2e-5,atol=2e-5)
    torch.testing.assert_close(b,(ref*g.sigmoid()).mean(1),rtol=2e-5,atol=2e-5)
    torch.testing.assert_close(c,h+y[:,None,:]*(2*inj.sigmoid())[:,:,None],rtol=2e-5,atol=2e-5)
    with pytest.raises(RuntimeError,match="overlaps"):
        torch.ops.strata_kitchen.hc_norm_out(h,w,h,1e-6)
