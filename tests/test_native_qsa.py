import pytest
import torch
from strata_kitchen.comfy.kv_cache import KVCache

def test_pool_fork_trim_and_append():
    k=torch.arange(24,dtype=torch.float32).reshape(3,2,4)
    p=KVCache.create(k,k+1,16)
    ptr=p.k.data_ptr()
    p.append(k,k+1)
    assert p.k.data_ptr()==ptr
    f=p.fork()
    f.trim(2);f.append(k+99,k+100)
    assert p.length==6 and f.length==5
    torch.testing.assert_close(p.views()[0][:3],k.half())
    torch.testing.assert_close(f.views()[0][2:],(k+99).half())

@pytest.mark.cuda
@pytest.mark.parametrize("dtype",[torch.float16,torch.float32])
def test_indexed_cuda(cuda_extension,dtype):
    d=cuda_extension
    q=torch.randn(3,16,256,device=d)
    k=torch.randn(77,2,256,device=d,dtype=dtype)
    v=torch.randn_like(k)
    ids=torch.arange(67,device=d).expand(3,-1).contiguous()
    valid=ids<torch.tensor([67,29,1],device=d)[:,None]
    tmp=q.new_empty(3,16,3,258);out=torch.empty_like(q)
    torch.ops.strata_kitchen.qsa_indexed_out(q,k,v,ids,valid,tmp,out,256**-.5)
    kk=k[ids].float().repeat_interleave(8,2)
    vv=v[ids].float().repeat_interleave(8,2)
    scores=torch.einsum("bhd,bthd->bht",q,kk)*256**-.5
    weights=scores.masked_fill(~valid[:,None,:],float("-inf")).softmax(-1)
    ref=torch.einsum("bht,bthd->bhd",weights,vv)
    torch.testing.assert_close(out,ref,rtol=2e-4,atol=2e-4)
