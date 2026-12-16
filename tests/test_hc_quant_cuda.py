import pytest
import torch
from strata_kitchen.q81 import q81_out,q81_workspace,q81_moe_out
from strata_kitchen.routed import ExpertSpec,make_bank,inputs
pytestmark=pytest.mark.cuda

@pytest.mark.parametrize("n",[1,5,17])
def test_hc_quant_exact(cuda_extension,n):
    dev=cuda_extension
    h=torch.randn(n,4,2048,device=dev)
    w=torch.randn(4,2048,device=dev)
    gate=torch.randn_like(h)
    a=torch.empty_like(h);b=torch.empty_like(h)
    q=torch.empty(n,8192//32*36,device=dev,dtype=torch.uint8)
    ref=torch.empty_like(q)
    torch.ops.strata_kitchen.hc_norm_out(h,w,a,1e-6)
    torch.ops.strata_kitchen.hc_norm_quant_out(h,w,b,q,1e-6)
    q81_out(a.flatten(1),ref)
    assert torch.equal(a,b)
    assert torch.equal(q,ref)
    c=torch.empty(n,2048,device=dev);d=torch.empty_like(c)
    q=torch.empty(n,2048//32*36,device=dev,dtype=torch.uint8)
    ref=torch.empty_like(q)
    torch.ops.strata_kitchen.hc_mix_out(a,gate,c)
    torch.ops.strata_kitchen.hc_mix_quant_out(a,gate,d,q)
    q81_out(c,ref)
    assert torch.equal(c,d)
    assert torch.equal(q,ref)

@pytest.mark.parametrize("n",[1,5])
def test_prequantized_routes(cuda_extension,n):
    dev=cuda_extension
    spec=ExpertSpec(8,2048,512,"IQ4_XS","IQ4_XS")
    raw=make_bank(spec).to(dev)
    x,ids,scores=(v.to(dev) for v in inputs(spec,n,4,pattern="hot"))
    old=q81_workspace(spec,n,4,dev);new=q81_workspace(spec,n,4,dev)
    sub=256 if n<4 else 128
    q81_moe_out(raw,spec,x,ids,scores,*old,group32=True,fused_subwarp=sub)
    q81_out(x,new[-2])
    q81_moe_out(raw,spec,x,ids,scores,*new,group32=True,fused_subwarp=sub,prequantized=True)
    for a,b in zip(old[1:],new[1:]):torch.testing.assert_close(a,b,rtol=0,atol=0)
