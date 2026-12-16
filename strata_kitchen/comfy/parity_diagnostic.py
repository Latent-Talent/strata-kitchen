"""Failure-only same-prefix replay; independent of timed qualification."""
import torch
from .qwen4_model import RequestState
from .autonomous_benchmark import prefill_sequence
from .prompt_benchmark import fork_state,pick

def diagnose_window(model,prompt,reference,candidate,index,check):
    if index<1:return {"reason":"first-token divergence; no verification window"}
    pos=0;round_info=None
    for r in candidate["rounds"]:
        keep=r["kept"]
        if pos<index<=pos+keep:
            round_info=r;break
        pos+=keep
    if round_info is None or "proposals" not in round_info:return {"reason":"no matching verification window"}
    window=[reference[pos]]+round_info["proposals"]
    row=index-pos-1
    if not 0<=row<len(window):return {"reason":"invalid replay row"}
    state=RequestState()
    y,h=prefill_sequence(model,prompt,state,check,512,False);del y,h
    for token in reference[:pos]:
        check();y,h=model([token],state,check,skip_logits=True);del y,h
    # Batch advances only a disposable branch; true prefix remains intact.
    branch=fork_state(state,borrow_tail=True)
    batch=[]
    y,h=model(window,branch,check,all_logits=True,on_layer=lambda i,x:batch.append(x[row].detach().clone()))
    batch_id=int(y[row].argmax());del y,h,branch
    seq=[]
    for j,token in enumerate(window[:row+1]):
        check()
        y,h=model([token],state,check,all_logits=True,
                  on_layer=(lambda i,x:seq.append(x[0].detach().clone())) if j==row else None)
        if j==row:seq_id=pick(y)
        del y,h
    # One compact report with exact discrepancies and relative L2 errors.
    layers=[]
    for i,(a,b) in enumerate(zip(batch,seq)):
        diff=a-b
        layers.append({"layer":i,"max_abs":float(diff.abs().max()),
            "relative_l2":float(diff.norm()/b.norm().clamp_min(1e-12)),
            "different_values":int((a!=b).sum())})
    return {"anchor_index":pos,"verification_row":row,"window":window,
        "eager_single_id":seq_id,"eager_batch_id":batch_id,
        "expected_id":reference[index] if index<len(reference) else None,
        "captured_id":candidate["generated_ids"][index] if index<len(candidate["generated_ids"]) else None,
        "layers":layers}
