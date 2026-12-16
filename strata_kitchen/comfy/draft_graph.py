"""Device-resident fixed-width draft chain, request scoped.

Follows Strata's device draft/refresh split: the real draft cache advances
only through the refreshed accepted prefix and anchor. Speculative
steps append into disposable cache tail; no CPU token reads between steps.
The packed token table is an additional bounded Torch allocation, not a
second copy of the model or an expanded float embedding matrix.
"""
from contextlib import ExitStack
import torch
from .graph_runtime import TargetGraphs
from .qwen4_model import SlabView,RequestState,rms,rope_factors

class DraftGraph(TargetGraphs):
    def __init__(self,model,state,dense_cap=0,screen=None,depth=4):
        if depth not in (4,6,8):raise ValueError('Unsupported captured draft depth')
        super().__init__(model,state,1,dense_cap=dense_cap,screen=screen)
        self.depth=depth
        self.origin=1
        self.refreshes=0
        self.table=None
        self.refresh_graphs={}
        self.refresh_runs=0
        self.refresh_captures=0
        self.initialized=False

    def __enter__(self):
        import comfy.ops as ops
        m=self.m
        try:
            for slab in (m.blocks[-1],m.head):
                ctx=ops.CastBiasWeightContext(slab.bank,input=None,dtype=torch.uint8,device=self.dev,bias_dtype=torch.uint8,offloadable=True)
                state=ctx.state
                w,bias=self.stack.enter_context(ctx)
                if bias is not None or w.device!=self.dev or w.numel()!=slab.bank.weight.numel() or len(state)!=3 or not isinstance(state[2][1],torch.device):
                    raise RuntimeError("Invalid pinned draft graph lease")
                self.raw.append(w)
            # Table is Q8_0 GGUF rows: 34 bytes per 32 values. Exact integer
            # decode matches the existing CPU embedding lookup.
            raw=m.embedding.raw
            if raw.shape!=(m.vocab,m.h//32*34) or str(raw.dtype)!="uint8":
                raise RuntimeError("Draft graph requires packed Q8_0 embeddings")
            self.table=torch.from_numpy(raw).to(self.dev)
            self.caller.synchronize()
            return self
        except BaseException:
            self.close()
            raise

    def _init(self):
        m=self.m;st=self.state
        self.pos=torch.empty((),device=self.dev,dtype=torch.long)
        self.token=torch.empty(1,device=self.dev,dtype=torch.long)
        self.hidden=torch.empty(1,m.hc,m.h,device=self.dev)
        self.steps=torch.zeros(1,device=self.dev,dtype=torch.long)
        self.group_steps=torch.arange(1,device=self.dev,dtype=torch.long)
        self.group_cols=torch.arange(4,device=self.dev,dtype=torch.long)
        self.proposals=torch.empty(self.depth,device=self.dev,dtype=torch.long)
        self.graph_state=RequestState(position=st.position)
        i=m.n
        pool=st.kv_pools[i]
        self.graph_state.kv_pools={i:pool}
        raw,pooled=st.index[i]
        a=raw.new_zeros(m.max_context,raw.shape[-1])
        b=pooled.new_zeros(m.max_context//4,pooled.shape[-1])
        a[:len(raw)].copy_(raw);b[:len(pooled)].copy_(pooled)
        self.graph_state.index={i:(a,b)}
        self.initialized=True
        self.views=[SlabView(slab,raw,m.mode,m.dense_tile,True)
                    for slab,raw in zip((m.blocks[-1],m.head),self.raw)]
        if self.dense_cap:
            pool.k[pool.length:self.dense_cap].zero_();pool.v[pool.length:self.dense_cap].zero_()
        if self.screen is None and getattr(m,'bitplane_head',False) and m.mode in ('fp32','strata_q81','strata_i8'):
            from .vhead import HeadScreen
            self.screen=HeadScreen(self.views[-1])

    def _refresh_body(self,buf,n):
        m=self.m;v,head=self.views;gs=self.graph_state
        # Use the same multirow projections as eager draft refresh. The
        # graph's Python width is fixed; positions remain device-resident.
        v._q81_source=v._q81_codes=None
        head._q81_source=head._q81_codes=None
        v.native_bf16=m.strata_router
        rows=self.table.index_select(0,buf["ids"]).reshape(n,-1,34)
        e=(rows[...,:2].contiguous().view(torch.float16).float()*rows[...,2:].contiguous().view(torch.int8).float()).reshape(n,m.h)
        hn=m.rms(buf["hidden"].flatten(1),v.plain("nextn.hnorm.weight"),m.eps).reshape_as(buf["hidden"])
        en=m.rms(e,v.plain("nextn.enorm.weight"),m.eps)[:,None,:].expand_as(hn)
        h=v.linear("nextn.eh_proj.weight",torch.cat((en,hn),dim=-1))
        positions=buf["pos"]+buf["steps"]
        rope=rope_factors(positions,m.nrot,m.rope_base,m.rope_factor)
        x,inj=m.mix(v,h,"hc_attn")
        # _attention consumes width and position from this object at
        # capture time. Restore them immediately after construction.
        old=(self.width,self.pos,self.group_steps)
        self.width,self.pos,self.group_steps=n,buf["pos"],buf["groups"]
        try:y=self._attention(v,x,gs,m.n,positions,rope)
        finally:self.width,self.pos,self.group_steps=old
        h=m.combine(h,y,inj)
        x,inj=m.mix(v,h,"hc_ffn")
        h=m.combine(h,m.ffn(v,x),inj)
        x,_=m.mix(v,h[-1:],"nextn.hc_head",output=True)
        if v._q81_source is x:head._q81_source=x;head._q81_codes=v._q81_codes
        if self.screen is not None:buf["first"].copy_(self.screen.select(head,x)[0])
        else:
            logits=head.linear("output.weight",x)
            value,idx=logits[-1].max(-1)
            buf["first"].copy_(torch.where(torch.isfinite(value),idx,-1))
        buf["last"].copy_(h[-1:])
        v._q81_source=v._q81_codes=None
        head._q81_source=head._q81_codes=None

    def refresh_and_chain(self,tokens,hidden):
        m=self.m;st=self.state;n=len(tokens);i=m.n
        if not 1<=n<=self.depth+1 or (not self.dense_cap and st.position<m.qsa_budget+5) or st.position+n+self.depth>min(m.max_context,self.dense_cap or m.max_context):
            raise RuntimeError("Invalid captured draft refresh")
        self.stream.wait_stream(self.caller)
        with torch.cuda.stream(self.stream):
            if not self.initialized:self._init()
            buf=self.refresh_graphs.get(n)
            if buf is None:
                buf={"ids":torch.empty(n,device=self.dev,dtype=torch.long),
                     "hidden":torch.empty(n,m.hc,m.h,device=self.dev),
                     "pos":torch.empty((),device=self.dev,dtype=torch.long),
                     "steps":torch.arange(n,device=self.dev,dtype=torch.long),
                     "groups":torch.arange((n+6)//4,device=self.dev,dtype=torch.long),
                     "first":torch.empty((),device=self.dev,dtype=torch.long),
                     "last":torch.empty(1,m.hc,m.h,device=self.dev),
                     "graph":None,"runs":0}
                self.refresh_graphs[n]=buf
            buf["ids"].copy_(torch.tensor(tokens,device=self.dev,dtype=torch.long))
            buf["hidden"].copy_(hidden);buf["pos"].fill_(st.position)
            if buf["runs"]==0:self._refresh_body(buf,n)
            elif buf["graph"] is None:
                buf["graph"]=torch.cuda.CUDAGraph()
                with torch.cuda.graph(buf["graph"],stream=self.stream,capture_error_mode="thread_local"):
                    self._refresh_body(buf,n)
                buf["graph"].replay();self.refresh_captures+=1
            else:buf["graph"].replay()
            buf["runs"]+=1;self.refresh_runs+=1
            st.position+=n
            # Publish only the true prefix. Graph branch writes beyond
            # logical length; eager fallback receives correctly sized views.
            pool=st.kv_pools[i]
            pool.length=st.position-self.origin
            st.kv[i]=pool.views()
            a,b=self.graph_state.index[i]
            st.index[i]=(a[:pool.length],b[:pool.length//4])
            self.pos.fill_(st.position);self.token.copy_(buf["first"].reshape(1))
            self.hidden.copy_(buf["last"])
            if self.runs==0:self._body()
            elif self.graph is None:
                self.graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph,stream=self.stream,capture_error_mode="thread_local"):
                    self._body()
                self.graph.replay();self.captures+=1
            else:self.graph.replay()
            ids=self.proposals.tolist()
        self.caller.wait_stream(self.stream)
        if any(t<0 for t in ids):raise RuntimeError("Nonfinite draft logits")
        self.runs+=1
        return ids

    def _body(self):
        m=self.m;v,head=self.views;gs=self.graph_state
        # First token is generated by the true-prefix refresh. The remaining
        # proposals are completely device resident. The state of the real prefix
        # is never advanced by this disposable branch.
        self.proposals[0:1].copy_(self.token)
        for j in range(1,self.depth):
            v._q81_source=v._q81_codes=None
            head._q81_source=head._q81_codes=None
            v.native_bf16=m.strata_router
            # Clamp invalid sentinel before gather; final result is checked.
            row=self.table.index_select(0,self.token.clamp(0,m.vocab-1)).reshape(1,-1,34)
            scale=row[...,:2].contiguous().view(torch.float16).float()
            e=(scale*row[...,2:].contiguous().view(torch.int8).float()).reshape(1,m.h)
            hn=m.rms(self.hidden.flatten(1),v.plain("nextn.hnorm.weight"),m.eps).reshape_as(self.hidden)
            en=m.rms(e,v.plain("nextn.enorm.weight"),m.eps)[:,None,:].expand_as(hn)
            h=v.linear("nextn.eh_proj.weight",torch.cat((en,hn),dim=-1))
            positions=self.pos+self.steps
            rope=rope_factors(positions,m.nrot,m.rope_base,m.rope_factor)
            x,inj=m.mix(v,h,"hc_attn")
            y=self._attention(v,x,gs,m.n,positions,rope)
            h=m.combine(h,y,inj)
            x,inj=m.mix(v,h,"hc_ffn")
            h=m.combine(h,m.ffn(v,x),inj)
            x,_=m.mix(v,h,"nextn.hc_head",output=True)
            if v._q81_source is x:head._q81_source=x;head._q81_codes=v._q81_codes
            if self.screen is not None:idx=self.screen.select(head,x)
            else:
                logits=head.linear("output.weight",x)
                values,idx=logits.max(-1)
                idx=torch.where(torch.isfinite(values),idx,-1)
            self.token.copy_(torch.where(self.token>=0,idx,-1))
            self.proposals[j:j+1].copy_(self.token)
            self.hidden.copy_(h)
            self.pos.add_(1)
        for view in self.views:view._q81_source=view._q81_codes=None

    def run_chain(self,first,hidden):
        st=self.state;m=self.m;i=m.n
        if self.closed or st.position< m.qsa_budget+5 or st.position+self.depth>m.max_context:
            raise RuntimeError("Invalid draft graph position")
        self.stream.wait_stream(self.caller)
        with torch.cuda.stream(self.stream):
            if self.graph_state is None:self._init()
            gs=self.graph_state
            pool=st.kv_pools[i]
            if gs.kv_pools[i].k.data_ptr()!=pool.k.data_ptr() or gs.kv_pools[i].v.data_ptr()!=pool.v.data_ptr():
                raise RuntimeError("Draft cache storage moved while graph active")
            if pool.shared or pool.borrowed_tail:
                raise RuntimeError("Draft graph needs exclusive cache tail")
            # Only the index cache's live prefix is copied. K/V tails are
            # overwritten in place and remain outside the real logical length.
            a,b=gs.index[i];raw,pooled=st.index[i]
            a[:len(raw)].copy_(raw);b[:len(pooled)].copy_(pooled)
            self.pos.fill_(st.position);self.token.copy_(first.reshape(1))
            self.hidden.copy_(hidden)
            if self.runs==0:self._body()
            elif self.graph is None:
                self.graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph,stream=self.stream,capture_error_mode="thread_local"):
                    self._body()
                self.graph.replay();self.captures+=1
            else:self.graph.replay()
            ids=self.proposals.tolist()
        self.caller.wait_stream(self.stream)
        if any(t<0 for t in ids):raise RuntimeError("Nonfinite draft logits")
        self.runs+=1
        return ids

    def export(self):
        # Disposable branch never publishes its cache lengths or histories.
        pass

    def close(self):
        try:
            self.stream.synchronize()
            for buf in self.refresh_graphs.values():
                if buf["graph"] is not None:buf["graph"].reset()
            self.refresh_graphs.clear()
        finally:
            try:super().close()
            finally:self.table=None
