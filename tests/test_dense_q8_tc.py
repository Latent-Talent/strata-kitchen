import pytest
import torch

@pytest.mark.cuda
@pytest.mark.parametrize("n",[8,16,19,64])
def test_q8_tc(cuda_extension,n):
    d=cuda_extension
    x=torch.randn(n,256,device=d)
    w=torch.randint(-127,128,(35,8,32),device=d,dtype=torch.int8)
    scale=torch.full((35,8,1),.01,device=d,dtype=torch.float16)
    raw=torch.cat((scale.view(torch.uint8),w.view(torch.uint8)),dim=-1).reshape(35,-1).contiguous()
    q=torch.empty(n,8*36,device=d,dtype=torch.uint8)
    torch.ops.strata_kitchen.q81_out(x,q)
    ref=torch.empty(n,35,device=d);out=torch.empty_like(ref)
    torch.ops.strata_kitchen.dense32_out(raw,x,ref,q,0,1)
    torch.ops.strata_kitchen.dense_q8_tc_out(raw,q,out)
    torch.testing.assert_close(out,ref,rtol=2e-4,atol=2e-4)
