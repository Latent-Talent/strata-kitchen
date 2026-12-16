import pytest
import torch
from strata_kitchen.dense32 import dense_out
from strata_kitchen.checkpoint_rows import decode_rows,ROW_BYTES
from strata_kitchen.q81 import q81_out,dequantize_q81
from strata_kitchen.routed import ExpertSpec,make_bank,inputs,workspace,grouped_out,dense_reference,check_parity
from strata_kitchen.q81 import q81_workspace,q81_moe_out,staged_reference
pytestmark=pytest.mark.cuda

@pytest.mark.parametrize("fmt",ROW_BYTES)
def test_direct_dense(cuda_extension,fmt):
    r,c,t=67,160,4
    rb=ROW_BYTES[fmt]
    raw=torch.randint(0,256,(r,c//32*rb),dtype=torch.uint8)
    raw.view(r,-1,rb)[...,:2]=torch.tensor([0,60],dtype=torch.uint8)
    x=torch.randn(t,c)*0.1
    a=x.to(cuda_extension);b=raw.to(cuda_extension)
    out=torch.empty(t,r,device=cuda_extension)
    q=torch.empty(t,c//32*36,dtype=torch.uint8,device=cuda_extension)
    q81_out(a,q)
    w=decode_rows(raw,fmt).double()
    for code,refx in ((None,x.double()),(q,dequantize_q81(q.cpu()).double())):
        dense_out(b,a,out,fmt,code)
        ref=refx@w.t()
        bound=refx.abs()@w.abs().t()
        assert torch.all((out.cpu().double()-ref).abs()<=2e-5*bound+1e-5)

@pytest.mark.parametrize("sub",[0,8,16])
def test_q4_0_mtp_experts(cuda_extension,sub):
    spec=ExpertSpec(8,256,512,"Q4_0","Q4_0")
    raw=make_bank(spec)
    x,i,w=inputs(spec,4,4)
    a,ids,scores=(v.to(cuda_extension) for v in (x,i,w))
    gpu=raw.to(cuda_extension)
    plan,mid,parts,out,xq,hq=q81_workspace(spec,4,4,cuda_extension)
    grouped_out(gpu,spec,a,ids,scores,plan,mid,parts,out)
    ref,p=dense_reference(raw,spec,x,i,w)
    check_parity(out,ref);check_parity(parts,p)
    q81_moe_out(gpu,spec,a,ids,scores,plan,mid,parts,out,xq,hq,group32=True,fused_subwarp=sub)
    m,p,y=staged_reference(raw,spec,xq.cpu(),hq.cpu(),i,w)
    check_parity(mid,m);check_parity(parts,p);check_parity(out,y)


@pytest.mark.parametrize("n",[5,7,8])
def test_wide_q81_tile_exact(cuda_extension,n):
    dev=cuda_extension
    rows,cols=67,2048
    raw=torch.randint(0,256,(rows,cols//32*34),dtype=torch.uint8,device=dev)
    raw.view(rows,-1,34)[...,:2]=torch.tensor([0,60],dtype=torch.uint8,device=dev)
    x=torch.randn(n,cols,device=dev)*0.1
    q=torch.empty(n,cols//32*36,dtype=torch.uint8,device=dev)
    q81_out(x,q)
    a=torch.empty(n,rows,device=dev);b=torch.empty_like(a)
    torch.ops.strata_kitchen.dense32_out(raw,x,a,q,0,4)
    torch.ops.strata_kitchen.dense32_out(raw,x,b,q,0,8)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
