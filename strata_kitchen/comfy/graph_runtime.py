"""Request-scoped Strata-style target graphs with AIMDO-owned weight leases.

Reference: Strata q4_engine.cu body_verify/body_commit at 68d642db54d4e41054f74ff09d9d173dbcaa446d.
CPU PLE/token-table lookup remains a graph boundary. Positions, cache writes,
causal validity, and recurrent commit execute from device inputs. All captured
weight pointers are protected by public CastBiasWeightContext leases, and
graphs are destroyed before those leases are released. No private VRAM cache.
"""
from contextlib import ExitStack
import logging
import torch
from .qwen4_model import SlabView,rope_factors
from .qsa import sparse_attention

log=logging.getLogger(__name__)

class TargetGraphs:
    def __init__(self,model,state,width,dense_cap=0,screen=None,embedding_table=None):
        self.m=model;self.state=state;self.width=width
        self.stack=ExitStack();self.raw=[];self.graph=None
        self.closed=False;self.runs=0;self.captures=0
        self.dev=model.compute_device
        self.stream=torch.cuda.Stream(device=self.dev)
        self.caller=torch.cuda.current_stream(self.dev)
        self.origin=0
        self.dense_cap=dense_cap
        self.screen=screen
        self.embedding_table=embedding_table
        self.prev=None
        self.views=[]
        self.graph_state=None

    def __enter__(self):
        import comfy.ops as ops
        try:
            # Acquire actual native pins, never rely on a stable pointer after
            # uncast. Sequential Comfy execution must own the model exclusively.
            for slab in list(self.m.blocks[:-1])+[self.m.head]:
                ctx=ops.CastBiasWeightContext(slab.bank,input=None,dtype=torch.uint8,device=self.dev,bias_dtype=torch.uint8,offloadable=True)
                state=ctx.state
                w,bias=self.stack.enter_context(ctx)
                if bias is not None or w.device!=self.dev or w.numel()!=slab.bank.weight.numel():
                    raise RuntimeError("Invalid graph weight lease")
                if len(state)!=3 or not isinstance(state[2][1],torch.device):
                    raise RuntimeError("Graph execution requires a pinned native vbar lease")
                self.raw.append(w)
            self.caller.synchronize()
            self.stream.wait_stream(self.caller)
            return self
        except BaseException:
            self.close()
            raise

    def _init(self):
        from .qwen4_model import RequestState
        st=self.state;m=self.m;n=self.width
        self.pos=torch.empty((),device=self.dev,dtype=torch.long)
        self.emb=torch.empty(n,m.h,device=self.dev)
        self.token_ids=torch.empty(n,device=self.dev,dtype=torch.long)
        # Transfer packed PLE rows and dequantize inside the graph.
        self.ple_raw=torch.empty(n*m.ple_hash.heads,m.table.row_bytes,device=self.dev,dtype=torch.uint8)
        from ..packed_tables import IQ4_VALUES
        self.iq4=torch.tensor(IQ4_VALUES,device=self.dev,dtype=torch.float32)
        self.steps=torch.arange(n,device=self.dev,dtype=torch.long)
        self.slots=torch.arange(m.max_context,device=self.dev,dtype=torch.long)
        self.groups=torch.arange(m.max_context//4,device=self.dev,dtype=torch.long)
        self.expected=torch.empty(n-1,device=self.dev,dtype=torch.long)
        self.keep=torch.empty((),device=self.dev,dtype=torch.long)
        self.result=torch.empty(n+1,device=self.dev,dtype=torch.long)
        # All persistent histories are fixed-size. The graph writes into
        # preallocated KV pools; no append/trim is captured as a Python slice.
        gs=RequestState(position=st.position)
        gs.delta=dict(st.delta);gs.gdn_transposed=st.gdn_transposed
        gs.conv={i:a.clone() for i,a in st.conv.items()}
        gs.ple_conv={i:a.clone() for i,a in st.ple_conv.items()}
        gs.kv_pools=dict(st.kv_pools)
        gs.index={}
        for i,(raw,pooled) in st.index.items():
            a=raw.new_zeros(m.max_context,raw.shape[-1])
            b=pooled.new_zeros(m.max_context//4,pooled.shape[-1])
            a[:len(raw)].copy_(raw);b[:len(pooled)].copy_(pooled)
            gs.index[i]=(a,b)
        self.graph_state=gs
        # Persistent pointers in capture: dynamic logical lengths live only
        # in pos/keep; no host metadata is consulted by captured kernels.
        self.views=[SlabView(slab,raw,m.mode,m.dense_tile,m.runtime_optimized,gs if m.reuse_workspace else None)
                    for slab,raw in zip(list(m.blocks[:-1])+[m.head],self.raw)]
        self.output=None
        if self.dense_cap:
            for pool in gs.kv_pools.values():
                pool.k[pool.length:self.dense_cap].zero_();pool.v[pool.length:self.dense_cap].zero_()
        if self.screen is None and getattr(m,'bitplane_head',False) and m.mode in ('fp32','strata_q81','strata_i8'):
            from .vhead import HeadScreen
            self.screen=HeadScreen(self.views[-1])

    def _attention(self,v,x,gs,i,positions,rope):
        m=self.m;t=self.width
        from .qwen4_model import rms,text_rope
        dim=v.plain("attn_q_norm.weight").numel()
        q=v.linear("attn_q.weight",x).reshape(t,-1,2,dim)
        q,gate=q[:,:,0,:],q[:,:,1,:]
        k=v.linear("attn_k.weight",x).reshape(t,-1,dim)
        val=v.linear("attn_v.weight",x).reshape_as(k)
        q=text_rope(m.rms(q,v.plain("attn_q_norm.weight"),m.eps),positions,m.nrot,m.rope_base,m.rope_factor,rope)
        k=text_rope(m.rms(k,v.plain("attn_k_norm.weight"),m.eps),positions,m.nrot,m.rope_base,m.rope_factor,rope)
        pool=gs.kv_pools[i]
        slots=positions-self.origin
        pool.k.index_copy_(0,slots,k.to(pool.k.dtype))
        pool.v.index_copy_(0,slots,val.to(pool.v.dtype))
        raw,pooled=gs.index[i]
        raw.index_copy_(0,slots,v.linear("indexer.k_proj.weight",x))
        # At most ceil(width/4)+1 groups are touched. Pad the last
        # incomplete group with stale/zero rows; it is excluded by the
        # selector until its four tokens become visible.
        gi=(slots[0]//4)+self.group_steps
        gi=gi.clamp(max=len(pooled)-1)
        ix=gi[:,None]*4+self.group_cols
        mean=raw[ix].mean(1)
        norm=text_rope(m.rms(mean,v.plain("indexer.k_norm.weight"),m.eps)[:,None,:],gi*4+self.origin,m.nrot,m.rope_base,m.rope_factor)[:,0,:]
        # Duplicate terminal indices carry identical values.
        pooled.index_copy_(0,gi,norm)
        if self.dense_cap and m.mode in ("strata_q81","strata_i8"):
            from .qsa import all_visible_indexed
            y=all_visible_indexed(q,pool.k,pool.v,slots,self.dense_cap,m.attn_scale or dim**-0.5)
            return v.linear("attn_output.weight",(y*gate.sigmoid()).flatten(1))
        if self.dense_cap:
            # A fixed causal bucket preserves dense SDPA below the QSA
            # threshold; positions and mask values change on device.
            import torch.nn.functional as F
            cap=self.dense_cap
            keys=torch.arange(cap,device=x.device)
            mask=keys[None,:]<=slots[:,None]
            y=F.scaled_dot_product_attention(q.to(pool.k.dtype).transpose(0,1)[None],
                pool.k[:cap].transpose(0,1)[None],pool.v[:cap].transpose(0,1)[None],
                attn_mask=mask,dropout_p=0.0,scale=m.attn_scale or dim**-0.5,enable_gqa=True)[0].transpose(0,1)
            return v.linear("attn_output.weight",(y.float()*gate.sigmoid()).flatten(1))
        qi=v.linear("indexer.q_proj.weight",x).reshape(t,-1,raw.shape[-1])
        qi=text_rope(m.rms(qi,v.plain("indexer.q_norm.weight"),m.eps),positions,m.nrot,m.rope_base,m.rope_factor,rope)
        width=m.qsa_budget+3
        ids=torch.empty(t,width,device=x.device,dtype=torch.long)
        valid=torch.empty_like(ids,dtype=torch.bool)
        scores=x.new_empty(t,len(pooled))
        torch.ops.strata_kitchen.qsa_select_dev_out(qi.contiguous(),pooled,scores,ids,valid,self.pos-self.origin,m.qsa_budget,getattr(m,'tensorcore_qsa',False))
        out=torch.empty_like(q.contiguous())
        tmp=x.new_empty(t,q.shape[1],(width+31)//32,dim+2)
        torch.ops.strata_kitchen.qsa_indexed_out(q.contiguous(),pool.k,pool.v,ids,valid,tmp,out,m.attn_scale or dim**-0.5)
        return v.linear("attn_output.weight",(out*gate.sigmoid()).flatten(1))

    def _decode_rows(self,raw,fmt):
        rb=34 if fmt=="Q8_0" else 18
        b=raw.reshape(raw.shape[0],-1,rb)
        d=b[...,:2].contiguous().view(torch.float16).float()
        if fmt=="Q8_0":q=b[...,2:].contiguous().view(torch.int8).float()
        else:
            q=b[...,2:]
            q=torch.cat((q&15,q>>4),dim=-1)
            q=q.float()-8 if fmt=="Q4_0" else self.iq4[q.long()]
        return (d*q).reshape(raw.shape[0],-1)

    def _body(self):
        m=self.m;gs=self.graph_state;t=self.width
        # All intermediate trace tensors belong to this capture. Reset
        # Python dictionaries only when constructing the graph, never replay.
        old_conv=dict(gs.conv);old_ple=dict(gs.ple_conv)
        gs.trace={"delta":{},"conv":{},"ple_conv":{}}
        e=self.emb if self.embedding_table is None else self._decode_rows(self.embedding_table.index_select(0,self.token_ids),m.embedding.format)
        ple=self._decode_rows(self.ple_raw,m.table.format).reshape(t,m.h)
        h=e[:,None,:].expand(-1,m.hc,-1).contiguous()
        positions=self.pos+self.steps
        rope=rope_factors(positions,m.nrot,m.rope_base,m.rope_factor)
        for i,v in enumerate(self.views[:-1]):
            v._q81_source=v._q81_codes=None
            v.native_bf16=m.strata_router
            if i==m.ple_layer:h=m.ple(v,h,ple,gs,i)
            x,inj=m.mix(v,h,"hc_attn")
            y=m.recurrent(v,x,gs,i) if "attn_qkv_gate.weight" in v.slab.entries else self._attention(v,x,gs,i,positions,rope)
            h=m.combine(h,y,inj)
            x,inj=m.mix(v,h,"hc_ffn")
            h=m.combine(h,m.ffn(v,x),inj)
        v=self.views[-1];v._q81_source=v._q81_codes=None;v.native_bf16=m.strata_router
        x,_=m.mix(v,h,"output_hc",output=True)
        if self.screen is not None:indices=self.screen.select(v,x)
        else:
            logits=v.linear("output.weight",x)
            values,indices=logits.max(-1)
            indices=torch.where(torch.isfinite(values),indices,-1)
        self.keep.copy_((indices[:-1]==self.expected).long().cumprod(0).sum()+1)
        for i,(k,val,gate,beta) in gs.trace["gdn_replay"].items():
            torch.ops.strata_kitchen.gdn_commit_dev(gs.delta[i],k,val,gate,beta,self.keep,gs.gdn_transposed)
        # Device-controlled accepted convolution histories. The destinations
        # remain the original fixed buffers across every graph replay.
        for kind,old in (("conv",old_conv),("ple_conv",old_ple)):
            for i,(p,hist) in gs.trace[kind].items():
                old[i].copy_(p.index_select(0,self.keep+torch.arange(hist,device=h.device)))
            setattr(gs,kind,old)
        self.result[0].copy_(self.keep)
        self.result[1:].copy_(indices)
        self.output=h
        gs.trace=None
        # Cached activations reference graph temporaries only; no stale
        # quantized activation object can survive into another graph.
        for v in self.views:v._q81_source=v._q81_codes=None

    def run(self,window):
        if self.closed or len(window)!=self.width:raise RuntimeError("Invalid graph window")
        m=self.m;st=self.state
        # CPU tables intentionally outside capture, as Strata's PLE split.
        e=m.embed(window) if self.embedding_table is None else None
        p=m.table.gather(m.ple_hash.indices(window,st.tokens).reshape(-1))
        self.stream.wait_stream(self.caller)
        with torch.cuda.stream(self.stream):
            if self.graph_state is None:
                self._init()
                self.group_steps=torch.arange((self.width+6)//4,device=self.dev,dtype=torch.long)
                self.group_cols=torch.arange(4,device=self.dev,dtype=torch.long)
            self.pos.fill_(st.position);self.ple_raw.copy_(p)
            if e is not None:self.emb.copy_(e)
            else:self.token_ids.copy_(torch.tensor(window,device=self.dev,dtype=torch.long))
            self.expected.copy_(torch.tensor(window[1:],device=self.dev,dtype=torch.long))
            if self.graph is None and self.runs==0:
                self._body() # warmup also executes the first real round
            elif self.graph is None:
                self.graph=torch.cuda.CUDAGraph()
                # Capture does not execute kernels. Fixed histories are the
                # same buffers used by warmup; launch exactly once.
                with torch.cuda.graph(self.graph,stream=self.stream,capture_error_mode="thread_local"):
                    self._body()
                self.graph.replay();self.captures+=1
            else:self.graph.replay()
            packed=self.result.tolist()
            hidden=self.output.clone() # next replay must not overwrite retained rows
        self.caller.wait_stream(self.stream)
        keep=packed[0]
        if not 1<=keep<=self.width or any(t<0 for t in packed[1:]):
            raise RuntimeError("Invalid graph verification result")
        st.position+=keep;st.tokens=(st.tokens+list(window[:keep]))[-m.ple_hash.ngram+1:]
        self.runs+=1
        return packed[1:],keep,hidden

    def export(self):
        if self.graph_state is None:return
        gs=self.graph_state;st=self.state
        st.delta=gs.delta;st.gdn_transposed=gs.gdn_transposed;st.conv=gs.conv;st.ple_conv=gs.ple_conv
        st.kv_pools=gs.kv_pools
        for i,pool in st.kv_pools.items():
            pool.length=st.position;st.kv[i]=pool.views()
        st.index={i:(a[:st.position],b[:st.position//4]) for i,(a,b) in gs.index.items()}

    def close(self):
        if self.closed:return
        self.closed=True
        try:
            self.stream.synchronize()
            self.export()
        finally:
            # Destroy capture and all references to its tensors before
            # unpinning native model storage. No graph survives a request.
            if self.graph is not None:self.graph.reset()
            self.graph=None;self.output=None;self.views.clear()
            self.graph_state=None;self.raw.clear();self.screen=None;self.embedding_table=None
            self.stack.close()
            self.caller.synchronize()

    def __exit__(self,*args):self.close()
