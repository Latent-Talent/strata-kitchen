import torch
from strata_kitchen.comfy.prompt_benchmark import fork_state
from strata_kitchen.comfy.qwen4_model import RequestState

def test_snapshot_mutable_and_replace_only_state():
    s=RequestState(position=7,tokens=[1,2],delta={0:torch.ones(3)},conv={0:torch.zeros(2)},kv={3:(torch.ones(2),torch.ones(2))})
    a=fork_state(s)
    s.delta[0].zero_();s.conv[0]=torch.ones(2);s.kv[3]=(torch.zeros(3),torch.zeros(3));s.tokens.append(3);s.position+=2
    assert a.position==7 and a.tokens==[1,2]
    assert torch.equal(a.delta[0],torch.ones(3))
    assert torch.equal(a.conv[0],torch.zeros(2))
    assert a.kv[3][0].shape==(2,)
