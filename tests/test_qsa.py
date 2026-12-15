import torch
from strata_kitchen.comfy.qsa import append_index,trim_index,select_tokens,sparse_attention

def test_selection_complete_groups_tail_and_ties():
    pooled=torch.tensor([[1.,0.],[1.,0.],[2.,0.]])
    qi=torch.tensor([[[1.,0.]],[[1.,0.]],[[1.,0.]]])
    ids,valid=select_tokens(qi,pooled,[3,9,13],4)
    assert ids[0][valid[0]].tolist()==[0,1,2]
    assert ids[1][valid[1]].tolist()==[0,1,2,3,8]
    assert ids[2][valid[2]].tolist()==[8,9,10,11,12]

def test_chunk_index_and_rollback():
    x=torch.arange(26,dtype=torch.float32).reshape(13,2)
    norm=lambda x,pos:x+pos[:,None]
    full=append_index(None,x,norm,1)
    a=append_index(None,x[:3],norm,1)
    b=append_index(a,x[3:11],norm,1)
    c=append_index(b,x[11:],norm,1)
    torch.testing.assert_close(c[1],full[1])
    trimmed=trim_index(c,7)
    replay=append_index(trimmed,x[7:],norm,1)
    torch.testing.assert_close(replay[1],full[1])

def test_sparse_attention_matches_independent_selected_oracle():
    rng=torch.Generator().manual_seed(17)
    rand=lambda *shape:torch.randn(*shape,generator=rng)
    q,k,v=rand(5,4,8),rand(13,2,8),rand(13,2,8)
    qi,pool=rand(5,2,4),rand(3,4)
    out=sparse_attention(q,k,v,qi,pool,4,8**-.5)
    expected=[]
    for j in range(5):
        count=9+j;g=count//4
        score=(qi[j]@pool[:g].T).relu().sum(0)
        selected=sorted(torch.argsort(score,descending=True,stable=True)[:1].tolist())
        ids=[i for group in selected for i in range(group*4,group*4+4)]+list(range(g*4,count))
        kk=k[ids].repeat_interleave(2,1);vv=v[ids].repeat_interleave(2,1)
        w=(torch.einsum("hd,thd->ht",q[j],kk)*8**-.5).softmax(-1)
        expected.append(torch.einsum("ht,thd->hd",w,vv))
    torch.testing.assert_close(out,torch.stack(expected),rtol=2e-5,atol=2e-5)
