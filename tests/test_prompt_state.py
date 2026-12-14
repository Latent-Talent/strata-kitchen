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


def test_speculation_accept_reject_and_refresh(monkeypatch):
    from strata_kitchen.comfy.prompt_benchmark import generate
    monkeypatch.setattr(torch.cuda,"synchronize",lambda dev:None)
    class Toy:
        compute_device=torch.device("cpu")
        max_context=32
        def model_logits(self,values):
            y=torch.full((len(values),32),-10.)
            for i,v in enumerate(values):y[i,v]=10.
            return y
        def __call__(self,tokens,state,check,all_logits=False):
            # Full prefix stored in both mutable delta and replace-only KV,
            # so an erroneous rollback is observable on subsequent calls.
            hist=state.kv.get(0,())[0].tolist() if 0 in state.kv else []
            assert len(hist)==state.position
            d=state.delta.setdefault(0,torch.zeros(1))
            assert int(d)==sum(hist)
            outputs=[]
            for token in tokens:
                hist.append(token);d.add_(token)
                outputs.append((sum(hist)%19)+1)
            state.kv[0]=(torch.tensor(hist),torch.tensor(hist))
            state.position+=len(tokens)
            return self.model_logits(outputs if all_logits else outputs[-1:]),torch.tensor(hist[-len(tokens):],dtype=torch.float32).reshape(-1,1,1)
        def draft(self,tokens,hidden,state,check):
            hist=state.kv.get(0,())[0].tolist() if 0 in state.kv else [1]
            assert len(hist)==state.position
            # The previous target hidden must correspond to the preceding
            # actual token, including a pending accepted draft refresh.
            for token,h in zip(tokens,hidden.flatten()):
                assert int(h)==hist[-1]
                hist.append(token)
            state.position+=len(tokens)
            state.kv[0]=(torch.tensor(hist),torch.tensor(hist))
            guess=(sum(hist)%19)+1
            if state.position%3==0:guess=(guess+1)%31
            return self.model_logits([guess]),torch.zeros(len(tokens),1,1)
    model=Toy()
    a=generate(model,[1,2],{31},12,lambda:None)
    b=generate(model,[1,2],{31},12,lambda:None,speculative=True)
    assert a["generated_ids"]==b["generated_ids"]
    assert 0<b["draft_accepted"]<b["draft_tried"]
    assert any(not x["accepted"] for x in b["rounds"])
    assert b["target_token_rows"]>=b["target_calls"]

def test_speculation_stops_at_accepted_eos(monkeypatch):
    from strata_kitchen.comfy.prompt_benchmark import generate
    monkeypatch.setattr(torch.cuda,"synchronize",lambda dev:None)
    class Toy:
        compute_device=torch.device("cpu")
        max_context=32
        def __call__(self,tokens,state,check,all_logits=False):
            state.position+=len(tokens)
            y=torch.zeros(len(tokens),10)
            for j,t in enumerate(tokens):y[j,t+1]=10
            return y if all_logits else y[-1:],torch.zeros(len(tokens),1,1)
        def draft(self,tokens,h,state,check):
            state.position+=len(tokens)
            y=torch.zeros(1,10);y[0,tokens[-1]+1]=10
            return y,torch.zeros(len(tokens),1,1)
    a=generate(Toy(),[1,2],{4},8,lambda:None)
    b=generate(Toy(),[1,2],{4},8,lambda:None,speculative=True)
    assert a["generated_ids"]==b["generated_ids"]==[3]
    assert a["stop_id"]==b["stop_id"]==4
    assert b["draft_accepted"]==1
