"""Torch-owned sparse QSA, following Strata q4lite's four-token selection.
Pinned reference: Niko1221/Strata 68d642db54d4e41054f74ff09d9d173dbcaa446d,
engine/tests/q4lite/q4_attn_ref.py and engine/src/q4lite/q4_attn.hpp.
Independent implementation for native lease compatibility. FP32 index scores,
stable lower-group-ID tie break; selected tokens are restored to causal order.
"""
import torch
import torch.nn.functional as F

GROUP=4

def append_index(old,raw,normalize_rope,origin):
    """Append immutable raw/pool caches; compute newly complete groups only.

    origin is absolute position of first cached token (draft starts at 1).
    The draft groups are relative to its first cached row. This convention
    needs independent MTP long-context parity against Strata.
    """
    if old is None:
        joined=raw
        pooled=raw[:0]
        complete=0
    else:
        prior,pooled=old
        joined=torch.cat((prior,raw),0)
        complete=len(pooled)
    end=len(joined)//GROUP
    if end>complete:
        mean=joined[complete*GROUP:end*GROUP].reshape(-1,GROUP,raw.shape[-1]).mean(1)
        pos=torch.arange(complete,end,device=raw.device)*GROUP+origin
        pooled=torch.cat((pooled,normalize_rope(mean,pos)),0)
    return joined,pooled

def trim_index(cache,keep):
    raw,pooled=cache
    return raw[:keep],pooled[:keep//GROUP]

def select_tokens(qi,pooled,counts,budget):
    """Fixed-width selected token IDs + validity mask (per query).
    counts are Python integers to avoid device-to-host scalar transfers.
    """
    if budget<GROUP or budget%GROUP or not counts:
        raise ValueError("Invalid QSA budget")
    dev=qi.device
    count=torch.tensor(counts,device=dev,dtype=torch.long)
    complete=count//GROUP
    ng=min(budget//GROUP,max(counts)//GROUP)
    if ng:
        # [query, indexer head, group]; no repeated KV or index weights.
        scores=(qi@pooled.T).relu().sum(1)
        groups=torch.arange(len(pooled),device=dev)
        scores=scores.masked_fill(groups[None,:]>=complete[:,None],float("-inf"))
        # Stable sort provides deterministic lower-ID ties, unlike topk.
        chosen=torch.argsort(scores,dim=-1,descending=True,stable=True)[:,:ng]
        chosen=chosen.sort(-1).values
        valid=chosen<complete[:,None]
        ids=(chosen[:,:,None]*GROUP+torch.arange(GROUP,device=dev)).flatten(1)
        valid=valid[:,:,None].expand(-1,-1,GROUP).reshape(len(counts),-1)
    else:
        ids=torch.empty((len(counts),0),device=dev,dtype=torch.long)
        valid=torch.empty_like(ids,dtype=torch.bool)
    tail=complete[:,None]*GROUP+torch.arange(GROUP-1,device=dev)
    ids=torch.cat((ids,tail),1)
    valid=torch.cat((valid,tail<count[:,None]),1)
    return ids.clamp(max=max(counts)-1),valid

def select_native(qi,pooled,first,budget):
    width=min(budget,(first+len(qi)-1)//4*4)+3
    ids=torch.empty((len(qi),width),device=qi.device,dtype=torch.long)
    valid=torch.empty_like(ids,dtype=torch.bool)
    scores=qi.new_empty((len(qi),len(pooled)))
    torch.ops.strata_kitchen.qsa_select_out(qi.contiguous(),pooled.contiguous(),scores,ids,valid,first,budget)
    return ids,valid

def sparse_attention(q,k,v,qi,pooled,budget,scale,query_tile=4,indexed_cuda=False):
    """Gather only selected KV tokens, without repeating them per query head.

    Bound temporary KV memory by query_tile, not prompt or context length.
    SDPA uses per-query batches and GQA; no full context attention matrix.
    """
    if q.ndim!=3 or k.shape!=v.shape or q.shape[1]%k.shape[1] or len(k)<len(q):
        raise ValueError("Invalid sparse QSA geometry")
    start=len(k)-len(q)
    outputs=[]
    for lo in range(0,len(q),query_tile):
        hi=min(len(q),lo+query_tile)
        if indexed_cuda and hasattr(torch.ops.strata_kitchen,'qsa_select_out'):
            ids,valid=select_native(qi[lo:hi],pooled,start+lo+1,budget)
        else:ids,valid=select_tokens(qi[lo:hi],pooled,list(range(start+lo+1,start+hi+1)),budget)
        if indexed_cuda:
            qq=q[lo:hi].contiguous()
            out=torch.empty_like(qq)
            splits=(ids.shape[1]+31)//32
            tmp=q.new_empty((len(qq),q.shape[1],splits,q.shape[2]+2))
            torch.ops.strata_kitchen.qsa_indexed_out(qq,k,v,ids.contiguous(),valid.contiguous(),tmp,out,scale)
            outputs.append(out)
            continue
        # [B, KV heads, selected, D], [B, query heads, 1, D]
        kk=k[ids].transpose(1,2).contiguous().float()
        vv=v[ids].transpose(1,2).contiguous().float()
        qq=q[lo:hi].unsqueeze(2)
        # Explicit grouped matmul avoids implicit KV repetition by SDPA math.
        b,nh,_,d=qq.shape
        nk=k.shape[1]
        qq=qq.reshape(b,nk,nh//nk,d)
        scores=(qq@kk.transpose(-1,-2))*scale
        scores=scores.masked_fill(~valid[:,None,None,:],float("-inf"))
        y=scores.softmax(-1)@vv
        outputs.append(y.reshape(b,nh,d))
    return torch.cat(outputs,0) if len(outputs)>1 else outputs[0]


def all_visible_indexed(q,k,v,slots,width,scale):
    """Device-causal dense selection with identical split-K arithmetic.

    Slots are cache-relative, zero based. The width may include masked
    capacity in a graph, but valid cells and their 32-cell chunk ordering
    are the same as the eager live-length view.
    """
    if width<1 or width>8192:
        raise ValueError("Invalid all-visible attention width")
    n,nh,dim=q.shape
    ids=torch.arange(width,device=q.device,dtype=torch.long)[None,:].expand(n,-1).contiguous()
    valid=(ids<=slots[:,None]).contiguous()
    out=torch.empty_like(q.contiguous())
    tmp=q.new_empty(n,nh,(width+31)//32,dim+2)
    torch.ops.strata_kitchen.qsa_indexed_out(q.contiguous(),k,v,ids,valid,tmp,out,scale)
    return out
