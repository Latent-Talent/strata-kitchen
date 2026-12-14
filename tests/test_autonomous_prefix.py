import torch
from strata_kitchen.comfy.qwen4_model import RequestState
from strata_kitchen.comfy.autonomous_benchmark import begin_trace,commit_prefix

def test_prefix_commit_all_state_types():
    state=RequestState(position=5,tokens=[1,2],delta={0:torch.zeros(2)},
        conv={0:torch.zeros(2,1)},ple_conv={1:torch.zeros(3,1)},
        kv={3:(torch.arange(5).view(-1,1),torch.arange(5).view(-1,1))})
    start=begin_trace(state)
    state.trace["delta"][0]=torch.tensor([[1.,2.],[3.,4.]])
    state.trace["conv"][0]=(torch.arange(5).view(-1,1),2)
    state.trace["ple_conv"][1]=(torch.arange(6).view(-1,1),3)
    state.delta[0].fill_(9)
    state.kv[3]=(torch.arange(8).view(-1,1),torch.arange(8).view(-1,1))
    state.position=8;state.tokens=[4,5]
    commit_prefix(state,start,[3,4,5],2,2)
    assert state.position==7 and state.tokens==[3,4] and state.trace is None
    assert state.delta[0].tolist()==[3.,4.]
    assert state.conv[0].flatten().tolist()==[2,3]
    assert state.ple_conv[1].flatten().tolist()==[2,3,4]
    assert state.kv[3][0].shape[0]==7

def test_full_keep_does_not_replace_state():
    s=RequestState(position=1,tokens=[1],delta={0:torch.ones(2)})
    a=begin_trace(s);s.position=2
    commit_prefix(s,a,[2],1,2)
    assert s.tokens==[1,2] and s.trace is None and s.delta[0].tolist()==[1,1]
