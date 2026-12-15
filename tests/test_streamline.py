import pytest
import torch
from strata_kitchen.comfy.qwen4_model import RequestState
from strata_kitchen.comfy.prompt_benchmark import pick,fork_state
from strata_kitchen.comfy.autonomous_benchmark import logits_ids,adaptive_cost_depth,QualificationFailure

def test_one_transfer_argmax():
    y=torch.tensor([[1.,3.,2.],[5.,2.,1.]])
    assert logits_ids(y)==[1,0]
    assert pick(y)==0
    y[-1,0]=float("nan")
    with pytest.raises(RuntimeError,match="Nonfinite"):
        pick(y)
    with pytest.raises(QualificationFailure,match="Nonfinite"):
        logits_ids(y)

def test_scratch_not_snapshotted():
    s=RequestState()
    a=s.workspace("test",lambda:torch.zeros(3))
    assert s.workspace("test",lambda:None) is a
    f=fork_state(s)
    assert not f.scratch

def test_routing_equivalence_without_ties():
    x=torch.randn(32,256,generator=torch.Generator().manual_seed(21))
    a,ids=x.softmax(-1).topk(8,dim=-1)
    b,ids2=x.topk(8,dim=-1)
    assert torch.equal(ids,ids2)
    torch.testing.assert_close(a/a.sum(-1,keepdim=True),b.softmax(-1))

def test_cost_depth():
    assert adaptive_cost_depth([])==4
    bad=[dict(kept=1,proposals=list(range(4)),draft_ms=8.,verify_ms=20.)]*8
    good=[dict(kept=9,proposals=list(range(8)),draft_ms=4.,verify_ms=40.)]*8
    assert adaptive_cost_depth(bad)==1
    assert adaptive_cost_depth(good)==8
