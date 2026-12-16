import numpy as np
import pytest
import torch
from strata_kitchen.expert_layout import pack_expert_tiles
from strata_kitchen.routed import ExpertSpec,make_bank,inputs,workspace,grouped_out
from strata_kitchen.q81 import q81_workspace,q81_moe_out

@pytest.mark.parametrize("fmt,bb",[("IQ4_XS",136),("Q4_0",144)])
@pytest.mark.parametrize("n",[1,5,17])
def test_tiled_experts_exact(cuda_extension,fmt,bb,n):
    spec=ExpertSpec(8,2048,512,fmt,fmt)
    raw=make_bank(spec)
    orig=raw.numpy()
    packed=np.empty_like(orig)
    for rows,cols,lo,hi in ((spec.intermediate,spec.hidden,0,spec.up_offset),
                            (spec.intermediate,spec.hidden,spec.up_offset,spec.down_offset),
                            (spec.hidden,spec.intermediate,spec.down_offset,spec.stride)):
        pack_expert_tiles(orig[:,lo:hi],packed[:,lo:hi],spec.experts,rows,cols,bb)
    dev=cuda_extension
    a=raw.to(dev);b=torch.from_numpy(packed).to(dev)
    x,ids,scores=(v.to(dev) for v in inputs(spec,n,4,pattern="hot"))
    old=workspace(spec,n,4,dev);new=workspace(spec,n,4,dev)
    grouped_out(a,spec,x,ids,scores,*old)
    grouped_out(b,spec,x,ids,scores,*new,tiled=True)
    for u,v in zip(old[1:],new[1:]):torch.testing.assert_close(u,v,rtol=0,atol=0)
    old=q81_workspace(spec,n,4,dev);new=q81_workspace(spec,n,4,dev)
    sub=256 if n<4 else 128
    q81_moe_out(a,spec,x,ids,scores,*old,group32=True,fused_subwarp=sub)
    q81_moe_out(b,spec,x,ids,scores,*new,group32=True,fused_subwarp=sub,tiled=True)
    for u,v in zip(old[1:],new[1:]):torch.testing.assert_close(u,v,rtol=0,atol=0)
