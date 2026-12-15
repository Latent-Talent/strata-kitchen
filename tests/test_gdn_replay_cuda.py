import pytest
import torch

@pytest.mark.cuda
@pytest.mark.parametrize("keep",[1,3,5])
def test_verify_replay_matches_window(cuda_extension,keep):
    d=cuda_extension
    s=torch.randn(128,32,128,device=d)*.01
    q=torch.randn(5,16,128,device=d)*.05
    k=torch.randn_like(q)
    v=torch.randn(5,32,128,device=d)
    g=-torch.rand(5,32,device=d);b=torch.rand_like(g)
    original=s.clone();ref=s.clone()
    y=torch.empty_like(v);r=torch.empty_like(v)
    trace=s.new_empty(4,*s.shape)
    torch.ops.strata_kitchen.gdn_window_out(ref,q,k,v,g,b,r,trace,False,False)
    torch.ops.strata_kitchen.gdn_verify_out(s,q,k,v,g,b,y)
    assert torch.equal(s,original)
    torch.testing.assert_close(y,r,rtol=0,atol=0)
    torch.ops.strata_kitchen.gdn_commit_dev(s,k,v,g,b,torch.tensor(keep,device=d))
    torch.testing.assert_close(s,ref if keep==5 else trace[keep-1],rtol=0,atol=0)

def test_exclusive_tail_does_not_copy():
    from strata_kitchen.comfy.kv_cache import KVCache
    k=torch.arange(24,dtype=torch.float32).reshape(3,2,4)
    p=KVCache.create(k,k,16)
    f=p.fork_tail()
    f.append(k+99,k+99)
    assert f.k.data_ptr()==p.k.data_ptr()
    assert p.length==3
    del f
    p.append(k+10,k+10)
    torch.testing.assert_close(p.views()[0][3:],(k+10).half())
