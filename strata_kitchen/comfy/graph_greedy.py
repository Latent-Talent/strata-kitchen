"""Request-scoped greedy decode using the same target graph with width one."""
from time import perf_counter
from .qwen4_model import RequestState
from .graph_runtime import TargetGraphs
from .autonomous_benchmark import prefill_sequence,sync
from .prompt_benchmark import pick

def generate_graph_greedy(model,ids,stops,max_new,check,*,on_tokens=None):
    if len(ids)<2 or max_new<1 or len(ids)+max_new>model.max_context:
        raise ValueError("Invalid graph greedy request")
    state=RequestState()
    sync(model);begin=perf_counter()
    y,_=prefill_sequence(model,ids,state,check,512,False);sync(model)
    prefill=perf_counter()-begin;token=pick(y);ttft=perf_counter()-begin
    del y
    output=[];rounds=[];stop=None;graph=None;gruns=gcaps=0
    dense=min(model.qsa_budget,((len(ids)+max_new+8+127)//128)*128) if len(ids)+max_new+8<=model.qsa_budget else 0
    try:
        while len(output)<max_new:
            check()
            if token in stops:stop=token;break
            output.append(token)
            if on_tokens is not None:on_tokens((token,))
            if len(output)==max_new:break
            start=perf_counter()
            enabled=bool(dense or state.position>=model.qsa_budget+4) and state.position+8<=min(model.max_context,dense or model.max_context)
            if graph is not None and not enabled:
                gruns+=graph.runs;gcaps+=graph.captures;graph.close();graph=None
            if enabled:
                if graph is None:
                    graph=TargetGraphs(model,state,1,dense_cap=dense)
                    graph.__enter__()
                a,keep,h=graph.run([token])
                if keep!=1:raise RuntimeError("Unexpected greedy keep count")
                token=a[0];del h
            else:
                y,h=model([token],state,check);token=pick(y);del y,h
            rounds.append({"kept":1,"wall_ms":(perf_counter()-start)*1000})
    finally:
        if graph is not None:
            gruns+=graph.runs;gcaps+=graph.captures;graph.close()
    sync(model);elapsed=perf_counter()-begin;dec=max(0.,elapsed-ttft)
    return {"generated_ids":output,"stop_id":stop,"rounds":rounds,"prefill_seconds":prefill,
        "ttft_seconds":ttft,"decode_seconds":dec,"total_seconds":elapsed,
        "prefill_tokens_per_second":len(ids)/max(prefill,1e-9),
        "decode_tokens_per_second":(len(output)-1)/dec if len(output)>1 and dec>0 else None,
        "draft_tried":0,"draft_accepted":0,"target_calls":len(rounds),"target_token_rows":len(rounds),
        "draft_seed_seconds":0.0,"graph_rounds":gruns,"graph_captures":gcaps}
