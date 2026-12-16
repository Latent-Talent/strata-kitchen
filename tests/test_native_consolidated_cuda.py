import pytest
import torch
from strata_kitchen.q81 import q81_out
pytestmark=pytest.mark.cuda

@pytest.mark.parametrize("tokens",[5,7,8,17])
def test_dense_i8_exact(cuda_extension,tokens):
    dev=cuda_extension
    r,c=67,2048
    w=torch.randint(0,256,(r,c//32*34),dtype=torch.uint8,device=dev)
    w.view(r,-1,34)[...,:2]=torch.tensor([0,60],dtype=torch.uint8,device=dev)
    x=torch.randn(tokens,c,device=dev)*0.1
    q=torch.empty(tokens,c//32*36,device=dev,dtype=torch.uint8);q81_out(x,q)
    ref=torch.empty(tokens,r,device=dev);out=torch.empty_like(ref)
    torch.ops.strata_kitchen.dense32_out(w,x,ref,q,0,4)
    torch.ops.strata_kitchen.dense_i8_exact_out(w,q,out)
    torch.testing.assert_close(out,ref,rtol=0,atol=0)

@pytest.mark.parametrize("tokens",[1,7,17])
def test_shared_gu_pair(cuda_extension,tokens):
    dev=cuda_extension;r,c=67,2048
    w=torch.randint(0,256,(r,c//32*34),dtype=torch.uint8,device=dev)
    w.view(r,-1,34)[...,:2]=torch.tensor([0,60],dtype=torch.uint8,device=dev)
    u=w.roll(1,0).contiguous()
    x=torch.randn(tokens,c,device=dev)*0.1
    q=torch.empty(tokens,c//32*36,device=dev,dtype=torch.uint8);q81_out(x,q)
    a=torch.empty(tokens,r,device=dev);b=torch.empty_like(a);ref=torch.empty_like(a)
    torch.ops.strata_kitchen.shared_gu_pair_out(w,u,q,a,b)
    for weight,out in ((w,a),(u,b)):
        torch.ops.strata_kitchen.dense32_out(weight,x,ref,q,0,4)
        torch.testing.assert_close(out,ref,rtol=0,atol=0)

def test_gdn_layout_and_finish(cuda_extension):
    dev=cuda_extension;n,hk,hv=7,2,4
    st=torch.randn(128,hv,128,device=dev)*0.01
    tr=st.permute(1,2,0).contiguous().view_as(st)
    q=torch.randn(n,hk,128,device=dev)*0.01;k=torch.randn_like(q)
    v=torch.randn(n,hv,128,device=dev)*0.01
    gate=-torch.rand(n,hv,device=dev);beta=torch.rand_like(gate)
    a=torch.empty_like(v);b=torch.empty_like(v)
    torch.ops.strata_kitchen.gdn_verify_out(st,q,k,v,gate,beta,a)
    torch.ops.strata_kitchen.gdn_verify_out(tr,q,k,v,gate,beta,b,True)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    keep=torch.tensor(5,device=dev,dtype=torch.long)
    torch.ops.strata_kitchen.gdn_commit_dev(st,k,v,gate,beta,keep)
    torch.ops.strata_kitchen.gdn_commit_dev(tr,k,v,gate,beta,keep,True)
    torch.testing.assert_close(st,tr.view(hv,128,128).permute(2,0,1),rtol=0,atol=0)
    z=torch.randn_like(a);w=torch.randn(128,device=dev)
    fa=torch.empty_like(a);fb=torch.empty_like(a)
    qa=torch.empty(n,hv*128//32*36,dtype=torch.uint8,device=dev);qb=torch.empty_like(qa)
    torch.ops.strata_kitchen.gdn_finish_out(a,z,w,fa,1e-6)
    q81_out(fa.flatten(1),qa)
    torch.ops.strata_kitchen.gdn_finish_quant_out(a,z,w,fb,qb,1e-6)
    torch.testing.assert_close(fa,fb,rtol=0,atol=0)
    assert torch.equal(qa,qb)
