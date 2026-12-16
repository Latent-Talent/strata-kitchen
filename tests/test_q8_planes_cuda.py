import pytest
import numpy as np
import torch
from strata_kitchen.q8_layout import pack_q8_planes
from strata_kitchen.q81 import q81_out
pytestmark=pytest.mark.cuda

@pytest.mark.parametrize("n",[1,5,7,17])
def test_planes_exact(cuda_extension,n):
    dev=cuda_extension;rows,cols=80,2048
    src=np.random.default_rng(3).integers(0,256,(rows,cols//32,34),dtype=np.uint8)
    src[...,:2]=[0,60]
    dst=np.empty(src.size,dtype=np.uint8)
    pack_q8_planes(src,dst,rows,cols)
    raw=torch.from_numpy(src.reshape(rows,-1)).to(dev)
    packed=torch.from_numpy(dst.reshape(rows,-1)).to(dev)
    x=torch.randn(n,cols,device=dev)*0.1
    q=torch.empty(n,cols//32*36,device=dev,dtype=torch.uint8);q81_out(x,q)
    ref=torch.empty(n,rows,device=dev);out=torch.empty_like(ref)
    for codes,mma in [(None,False),(q,False),(q,True)]:
        torch.ops.strata_kitchen.dense32_out(raw,x,ref,codes,0,4)
        torch.ops.strata_kitchen.dense_q8_planes_out(packed,x,out,codes,4,mma)
        torch.testing.assert_close(out,ref,rtol=0,atol=0)
