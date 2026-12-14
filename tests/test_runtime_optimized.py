import torch

from strata_kitchen.comfy.qwen4_model import RequestState, SlabView, rope_factors, text_rope
from strata_kitchen.comfy.autonomous_benchmark import begin_trace, commit_prefix
from strata_kitchen.comfy import qwen4_model


def test_shared_rotary_factors_match_independent_calls():
    positions=torch.arange(17,24)
    factors=rope_factors(positions,16,10000.,2.)
    for heads in (2,8):
        x=torch.randn(7,heads,32)
        a=text_rope(x,positions,16,10000.,2.)
        b=text_rope(x,positions,16,10000.,2.,factors)
        torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_q81_reuse_is_scoped_to_identical_activation(monkeypatch):
    calls=[]
    def quant(x,out):
        calls.append(x)
        out.fill_(len(calls))
    monkeypatch.setattr(qwen4_model,"q81_out",quant)
    v=SlabView(None,torch.empty(1,dtype=torch.uint8),"fast",reuse_q81=True)
    x=torch.randn(2,32)
    a=v.activation_codes(x,x)
    assert v.activation_codes(x,x) is a
    y=x.clone()
    b=v.activation_codes(y,y)
    assert b is not a
    assert len(calls)==2
    assert v.activation_codes(x,x) is not a
    assert len(calls)==3
    control=SlabView(None,torch.empty(1,dtype=torch.uint8),"fast")
    assert control.activation_codes(x,x) is not control.activation_codes(x,x)
    assert len(calls)==5


def test_prefix_kv_view_preserves_fork_and_append():
    state=RequestState(position=5,tokens=[1,2])
    start=begin_trace(state)
    k=torch.arange(8).reshape(-1,1)
    v=k+100
    state.kv[0]=(k,v)
    state.position=8
    commit_prefix(state,start,[3,4,5],2,2,reuse_kv=True)
    a,b=state.kv[0]
    assert a.data_ptr()==k.data_ptr() and b.data_ptr()==v.data_ptr()
    assert a.flatten().tolist()==list(range(7))
    state.kv[0]=(torch.cat((a,torch.tensor([[99]]))),torch.cat((b,torch.tensor([[199]]))))
    assert k[-1].item()==7 and v[-1].item()==107
    assert state.kv[0][0][-1].item()==99


def test_seed_only_dispatch_preserves_legacy_control():
    from strata_kitchen.comfy.qwen4_model import Qwen4TextModel
    class Toy:
        runtime_optimized=True
        def draft(self,*args,**kwargs):
            self.seed=kwargs["seed_only"]
    t=Toy()
    Qwen4TextModel.seed_draft(t,[1],None,RequestState())
    assert t.seed is True
    t.runtime_optimized=False
    Qwen4TextModel.seed_draft(t,[1],None,RequestState())
    assert t.seed is False
