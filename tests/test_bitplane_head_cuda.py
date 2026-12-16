import pytest
import torch
from strata_kitchen.q81 import q81_out

@pytest.mark.parametrize("n",[1,5,9])
@pytest.mark.parametrize("quantized",[False,True])
def test_bitplane_fp32(cuda_extension,n,quantized):
    d="cuda"
    rows,cols=128,256
    x=torch.randn(n,cols,device=d)
    scales=torch.full((rows,cols//32,1),0.01,device=d,dtype=torch.float16)
    codes=torch.randint(-128,128,(rows,cols//32,32),device=d,dtype=torch.int8)
    raw=torch.cat((scales.view(torch.uint8),codes.view(torch.uint8)),dim=-1).reshape(rows,-1).contiguous()
    hi=torch.empty(rows*cols//2,device=d,dtype=torch.uint8)
    scale=torch.empty(rows*cols//32,device=d,dtype=torch.int16)
    rho=torch.empty(rows*8,device=d,dtype=torch.int16)
    wn=torch.empty_like(rho)
    torch.ops.strata_kitchen.vhead_repack_out(raw,hi,scale,rho,wn)
    q=torch.empty(n,cols//32*36,device=d,dtype=torch.uint8)
    q81_out(x,q)
    b=q.reshape(n,-1,36)
    xq=(b[...,:2].contiguous().view(torch.float16).float()*b[...,4:].contiguous().view(torch.int8).float()).reshape_as(x)
    err=(x-xq).reshape(n,8,-1).square().sum(-1).sqrt()
    if quantized:err.zero_()
    f=lambda *s:torch.empty(s,device=d)
    l=lambda:torch.empty(n,device=d,dtype=torch.long)
    out=l()
    torch.ops.strata_kitchen.vhead_argmax_out(raw,x,q,hi,scale,rho,wn,err,f(n),f(n,8),f(n,cols//32),torch.empty(n,device=d,dtype=torch.int32),f(n,rows//16),l(),l(),out,quantized)
    ref=f(n,rows)
    torch.ops.strata_kitchen.dense32_out(raw,x,ref,q if quantized else None,0,4)
    torch.testing.assert_close(out,ref.argmax(-1),rtol=0,atol=0)
