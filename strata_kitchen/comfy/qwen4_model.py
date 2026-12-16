"""Bounded text-only Qwen4exp GGUF forward. Explicit native owner.

Reference math: llama.cpp qwen4exp.cpp blob 1c21d3060a0c4dd885cd2e28d24b4eecd9490f57.
Strata q4lite HC/GDN/attention conventions, native Torch-owned state.
Only short contexts for which QSA keeps all complete visible pools and tail.
No long-context QSA approximation, image inputs, LoRA, or persistent graphs.
"""
from dataclasses import dataclass,field
from math import sqrt
from time import perf_counter
import logging
import numpy as np
import torch
import torch.nn.functional as F
from ..checkpoint import metadata,spec_for,raw_rows
from ..checkpoint_rows import PhysicalRows,decode_rows,ROW_BYTES
from ..ple import PLEHash
from ..dense32 import dense_out
from ..q8_layout import pack_q8_planes
from ..expert_layout import pack_expert_tiles
from ..routed import grouped_out,workspace
from ..q81 import q81_out,q81_workspace,q81_moe_out
from ..gdn import gdn_step_out
from .slab_backing import SlabBacking,cool_sources

log=logging.getLogger(__name__)
GIB=1024**3
MIB=1024**2
ALIGN=256

def align(n,a=ALIGN):return (n+a-1)//a*a

def rms(x,w,eps):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+eps)*w

def causal_conv(x,w,history,dilation=1):
    """x [T,C], weight [C,K], history [(K-1)*dilation,C]."""
    k=w.shape[-1]
    hist=(k-1)*dilation
    if history is None:history=x.new_zeros(hist,x.shape[-1])
    if history.shape!=(hist,x.shape[-1]):raise ValueError("Bad convolution history")
    p=torch.cat((history,x),dim=0)
    y=torch.zeros_like(x)
    for j in range(k):
        y=y+p[j*dilation:j*dilation+len(x)]*w[:,j]
    return y,p[-hist:].clone() if hist else p[:0].clone()

def causal_mask(positions,keys):
    # The draft cache may begin at absolute position 1, not 0.
    # The last visible key always shares the final query position.
    key_positions=positions[-1]+1-keys+torch.arange(keys,device=positions.device)
    return key_positions[None,:]<=positions[:,None]

def rope_factors(positions,nrot,base,factor=1.0):
    """One set of position-dependent factors for all attention layers."""
    if nrot<=0 or nrot%2:raise ValueError("Unsupported rotary dimension")
    freq=base**(-torch.arange(0,nrot,2,device=positions.device,dtype=torch.float32)/nrot)
    phase=positions.float()[:,None,None]*freq[None,None,:]/factor
    return phase.cos(),phase.sin()

def text_rope(x,positions,nrot,base,factor=1.0,factors=None):
    """Text IMRoPE: all position axes equal; split-half GGML NEOX pairing."""
    if not 0<nrot<=x.shape[-1] or nrot%2:raise ValueError("Unsupported rotary dimension")
    a,b=x[...,:nrot//2],x[...,nrot//2:nrot]
    c,s=rope_factors(positions,nrot,base,factor) if factors is None else factors
    return torch.cat((a*c-b*s,b*c+a*s,x[...,nrot:]),dim=-1)

@dataclass(frozen=True)
class Entry:
    name:str
    offset:int
    size:int
    fmt:str
    shape:tuple
    layout:str='gguf'

def entries_for(ckpt,index):
    prefix=f"blk.{index}." if index is not None else ""
    if index is None:names=("output.weight","output_hc_down.weight","output_hc_norm.weight","output_hc_up.weight")
    else:names=tuple(n for n in ckpt.tensors if n.startswith(prefix) and not n.endswith(("ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight")))
    entries={}
    offset=0
    for name in names:
        t=ckpt.tensors[name];fmt=t.tensor_type.name
        if fmt not in ("F32","BF16","Q8_0","Q4_0","IQ4_NL"):raise ValueError("Unsupported layer tensor "+name+" "+fmt)
        shape=tuple(map(int,t.shape))
        size=int(t.data.nbytes)
        if fmt in ROW_BYTES:
            if len(shape)!=2 or shape[0]%32 or size!=shape[0]//32*ROW_BYTES[fmt]*shape[1]:
                raise ValueError("Invalid packed matrix "+name)
        elif size!=int(np.prod(shape))*(4 if fmt=="F32" else 2):
            raise ValueError("Invalid plain tensor "+name)
        offset=align(offset)
        # Repack large dense Q8 projections only. Output/head and paired
        # shared GU keep their existing ABI; expert banks are unchanged.
        planes=(index is not None and fmt=='Q8_0' and shape[0]%1024==0 and shape[1]>=2048 and shape[1]%16==0 and not name.endswith(('ffn_gate_shexp.weight','ffn_up_shexp.weight')))
        entries[name.removeprefix(prefix)]=Entry(name,offset,size,fmt,shape,'q8_planes16' if planes else 'gguf')
        offset+=size
    spec=None;expert_offset=None
    if index is not None:
        spec,_=spec_for(ckpt.tensors,index)
        expert_offset=align(offset)
        offset=expert_offset+spec.experts*spec.stride
    return entries,spec,expert_offset,align(offset)

class LayerSlab(torch.nn.Module):
    """One native cast per connected block, no nested casts or retained pointers."""
    def __init__(self,ckpt,index,layout,backing,tile_experts=False):
        super().__init__()
        import comfy.ops as ops
        self.index=index
        self.entries,self.spec,self.expert_offset,size=layout
        self.tiled_experts=bool(tile_experts and self.spec is not None and self.spec.gate_up_format in ('IQ4_XS','Q4_0') and self.spec.down_format in ('IQ4_XS','Q4_0'))
        raw=torch.zeros(1,size,dtype=torch.uint8)
        dest=raw.numpy().reshape(-1)
        for e in self.entries.values():
            source=ckpt.tensors[e.name].data.view(np.uint8).reshape(-1)
            target=dest[e.offset:e.offset+e.size]
            if e.layout=='q8_planes16':pack_q8_planes(source,target,e.shape[1],e.shape[0])
            else:np.copyto(target,source)
        if self.spec is not None:
            spec,(g,u,d,_)=spec_for(ckpt.tensors,index)
            bank=dest[self.expert_offset:self.expert_offset+spec.experts*spec.stride].reshape(spec.experts,spec.stride)
            for tensor,rows,rb,lo,hi in ((g,spec.intermediate,spec.gu.row_bytes,0,spec.up_offset),
                                      (u,spec.intermediate,spec.gu.row_bytes,spec.up_offset,spec.down_offset),
                                      (d,spec.hidden,spec.down.row_bytes,spec.down_offset,spec.stride)):
                src=raw_rows(tensor,spec.experts*rows,rb).reshape(spec.experts,-1)
                if self.tiled_experts:
                    cols=spec.hidden if lo<spec.down_offset else spec.intermediate
                    pack_expert_tiles(src,bank[:,lo:hi],spec.experts,rows,cols,rb//(cols//256))
                else:
                    np.copyto(bank[:,lo:hi],src)
                    if not np.array_equal(bank[:,lo:hi],src):raise RuntimeError("Expert packing mismatch")
        self.bank=ops.manual_cast.Linear(size,1,bias=False,device="cpu",dtype=torch.uint8)
        mapped=backing.map(raw)
        self.bank.weight=torch.nn.Parameter(mapped,requires_grad=False)
        if getattr(self.bank.weight.untyped_storage(),"_comfy_tensor_file_slice",None) is None:
            raise RuntimeError("Native file slice lost during parameter registration")
        del dest,raw,mapped
        cool_sources(ckpt)

class SlabView:
    """Request-local view of the current native lease; never store on model."""
    def __init__(self,slab,raw,mode,dense_tile=1,reuse_q81=False,scratch=None):
        self.slab,self.raw,self.mode=slab,raw.reshape(-1),mode
        self.dense_tile=dense_tile
        self.reuse_q81=reuse_q81
        self.scratch=scratch
        self.native_bf16=False
        self.tensorcore_q8=False
        self.native_verify_moe=False
        self._q81_source=None
        self._q81_codes=None

    def activation_codes(self,x,a):
        # Only identical, unmodified FP32 activation objects inside this lease.
        # Strong reference prevents allocator address reuse; never retain weights.
        if self.reuse_q81 and self._q81_source is x:
            return self._q81_codes
        q=torch.empty(len(a),a.shape[1]//32*36,dtype=torch.uint8,device=a.device)
        q81_out(a,q)
        if self.reuse_q81:
            self._q81_source=x
            self._q81_codes=q
        return q
    def plain(self,name):
        e=self.slab.entries[name]
        if e.fmt not in ("F32","BF16"):raise ValueError("Expected plain tensor "+name)
        return self.raw[e.offset:e.offset+e.size].view(torch.float32 if e.fmt=="F32" else torch.bfloat16).reshape(tuple(reversed(e.shape))).float()
    def linear(self,name,x):
        e=self.slab.entries[name]
        if len(e.shape)==1:return x@self.plain(name)
        if len(e.shape)!=2 or x.shape[-1]!=e.shape[0]:raise ValueError("Invalid projection "+name)
        a=x.float().reshape(-1,e.shape[0]).contiguous()
        if e.fmt=="BF16" and self.native_bf16 and len(a)<=16 and a.shape[1]%256==0 and e.offset%16==0:
            w=self.raw[e.offset:e.offset+e.size].view(torch.bfloat16).reshape(e.shape[1],e.shape[0])
            out=a.new_empty(len(a),e.shape[1])
            torch.ops.strata_kitchen.strata_bf16_out(w,a,out)
            return out.reshape(*x.shape[:-1],e.shape[1])
        if e.fmt=="F32" and self.mode in ("strata_q81","strata_i8") and a.shape[1]%128==0:
            w=self.plain(name).contiguous()
            if w.data_ptr()%16:w=w.clone()
            if a.data_ptr()%16:a=a.clone()
            out=a.new_empty(len(a),e.shape[1])
            torch.ops.strata_kitchen.strata_f32_out(w,a,out)
            return out.reshape(*x.shape[:-1],e.shape[1])
        if e.fmt in ("F32","BF16"):return (a@self.plain(name).T).reshape(*x.shape[:-1],e.shape[1])
        raw=self.raw[e.offset:e.offset+e.size].view(e.shape[1],-1)
        out=torch.empty(a.shape[0],e.shape[1],dtype=torch.float32,device=a.device)
        # Actual checkpoint timings: Q8_1 wins vocabulary head and larger
        # multi-token matrices; avoid extra quant launch on small decode mats.
        q=None
        if self.mode in ("all_q81","strata_q81","strata_i8") or (self.mode in ("fast","group32","fused8","fused16") and (e.shape[1]>=65536 or (len(a)>=4 and e.size>=8*MIB))):
            q=self.activation_codes(x,a)
        if e.layout=="q8_planes16":
            tile=8 if 5<=len(a)<=8 else self.dense_tile
            mma=self.mode=="strata_i8" and q is not None and 5<=len(a)<=512
            torch.ops.strata_kitchen.dense_q8_planes_out(raw,a,out,q,tile,mma)
        elif self.mode=="strata_i8" and e.fmt=="Q8_0" and q is not None and 5<=len(a)<=512 and 2048<=e.shape[1]<65536 and e.shape[0]%1024==0:
            torch.ops.strata_kitchen.dense_i8_exact_out(raw,q,out)
        elif self.tensorcore_q8 and e.fmt=="Q8_0" and q is not None and 8<=len(a)<=512 and e.shape[1]<65536:
            torch.ops.strata_kitchen.dense_q8_tc_out(raw,q,out)
        elif self.dense_tile>1 and len(a)>1:
            # Cover the entire verification window with one weight-row
            # load, rather than two independent four-column tiles.
            tile=8 if self.mode=="strata_i8" and 5<=len(a)<=8 else self.dense_tile
            torch.ops.strata_kitchen.dense32_out(raw,a,out,q,("Q8_0","Q4_0","IQ4_NL").index(e.fmt),tile)
        else:dense_out(raw,a,out,e.fmt,q)
        return out.reshape(*x.shape[:-1],e.shape[1])
    def shared_expert(self,x):
        ge=self.slab.entries["ffn_gate_shexp.weight"]
        ue=self.slab.entries["ffn_up_shexp.weight"]
        if self.mode=="strata_i8" and ge.fmt==ue.fmt=="Q8_0" and ge.shape==ue.shape:
            a=x.float().contiguous()
            q=self.activation_codes(x,a)
            g=self.raw[ge.offset:ge.offset+ge.size].view(ge.shape[1],-1)
            u=self.raw[ue.offset:ue.offset+ue.size].view(ue.shape[1],-1)
            gv=a.new_empty(len(a),ge.shape[1]);uv=torch.empty_like(gv)
            torch.ops.strata_kitchen.shared_gu_pair_out(g,u,q,gv,uv)
            return self.linear("ffn_down_shexp.weight",F.silu(gv)*uv)
        return self.linear("ffn_down_shexp.weight",F.silu(self.linear("ffn_gate_shexp.weight",x))*self.linear("ffn_up_shexp.weight",x))
    def expert(self,x,ids,scores):
        spec=self.slab.spec
        raw=self.raw[self.slab.expert_offset:self.slab.expert_offset+spec.experts*spec.stride].view(spec.experts,spec.stride)
        t,k=ids.shape
        a=x.float().contiguous();ids=ids.long().contiguous();scores=scores.float().contiguous()
        if t*k>4096:raise ValueError("Routed batch exceeds supported capacity")
        def allocate():
            return workspace(spec,t,k,a.device) if self.mode=="fp32" else q81_workspace(spec,t,k,a.device)
        # One bounded scratch width per state, independent of layer or bank.
        # Output is consumed into a new FFN tensor before the next lease.
        key=(spec.experts,spec.hidden,spec.intermediate,t,k,a.device,self.mode=="fp32")
        if self.scratch is None:
            buffers=allocate()
        else:
            if key not in self.scratch.scratch:
                self.scratch.scratch.clear()
            buffers=self.scratch.workspace(key,allocate)
        if self.mode=="fp32":
            plan,mid,parts,out=buffers
            grouped_out(raw,spec,a,ids,scores,plan,mid,parts,out,tile=1 if t==1 else 4,tiled=self.slab.tiled_experts)
        else:
            plan,mid,parts,out,xq,hq=buffers
            sub={"group32":0,"fused8":8,"fused16":16}.get(self.mode,(8 if spec.gate_up_format=="Q4_0" else 16) if t==1 else 0)
            if self.native_verify_moe and 2<=t<=16:sub=32
            if self.mode in ('strata_q81','strata_i8') and spec.gate_up_format in ('IQ4_XS','Q4_0') and spec.down_format in ('IQ4_XS','Q4_0'):
                # Fused GU improved single-row decode but the last
                # measured multirow path regressed; retain qualified
                # unfused MMA for batched verification/prefill.
                sub=(256 if t<4 else 128) if self.mode=='strata_i8' else 64
            # The fused HC mix produced these codes from this exact tensor.
            # Do not re-quantize or copy to the otherwise unused scratch xq.
            prequantized=self.reuse_q81 and self.mode=="strata_i8" and self._q81_source is x
            if prequantized:xq=self._q81_codes
            q81_moe_out(raw,spec,a,ids,scores,plan,mid,parts,out,xq,hq,group32=True,fused_subwarp=sub,tiled=self.slab.tiled_experts,prequantized=prequantized)
            # The shared expert immediately consumes the same input.
            # Reuse codes written by the routed kernel instead of
            # launching a second activation quantizer. This view's
            # cache is cleared at the layer/capture boundary.
            if self.reuse_q81 and self.mode in ("strata_q81","strata_i8"):
                self._q81_source=x
                self._q81_codes=xq
        return out

@dataclass
class RequestState:
    position:int=0
    tokens:list=field(default_factory=list)
    conv:dict=field(default_factory=dict)
    delta:dict=field(default_factory=dict)
    gdn_transposed:bool=False
    kv:dict=field(default_factory=dict)
    ple_conv:dict=field(default_factory=dict)
    valid:bool=True
    trace:object=None
    index:dict=field(default_factory=dict,repr=False)
    kv_pools:dict=field(default_factory=dict,repr=False)
    # Only scratch, never state or leased weights. Kept per request and width.
    scratch:dict=field(default_factory=dict,repr=False)

    def workspace(self,key,create):
        if key not in self.scratch:self.scratch[key]=create()
        return self.scratch[key]

class Qwen4TextModel(torch.nn.Module):
    def __init__(self,ckpt,device,check,host_available,mode="fp32",scratch_dir=None,on_assembly=None,tile_experts=False):
        super().__init__()
        self.device=torch.device("cpu")
        self.compute_device=device
        self.mode=mode
        self.gdn_mode="step"
        self.dense_tile=1
        self.fused_gdn=False
        self.attention_mode="repeat"
        self.runtime_optimized=False
        self.fused_hc=False
        self.reuse_workspace=False
        self.fast_routing=False
        self.strata_router=False
        self.tensorcore_q8=False
        self.native_verify_moe=False
        self.target_graphs=False
        self.draft_graphs=False
        self.bitplane_head=False
        self.tensorcore_qsa=False
        self.profile_callback=None
        if ckpt.architecture!="qwen4exp" or ckpt.nextn_predict_layers!=1:raise ValueError("Expected qwen4exp with one MTP block")
        reader=ckpt.readers[0];prefix=ckpt.architecture+"."
        def get(key,default=None):
            v=metadata(reader,prefix+key,default)
            if v is None:raise ValueError("Missing metadata "+prefix+key)
            return v
        self.n=ckpt.block_count;self.k=ckpt.top_k
        self.h=int(get("embedding_length"));self.hc=int(get("hyper_connection.count"))
        self.eps=float(get("attention.layer_norm_rms_epsilon"))
        self.hk=int(get("ssm.group_count"));self.hv=int(get("ssm.time_step_rank"));self.ds=int(get("ssm.state_size"))
        self.qsa_budget=int(get("attention.indexer.top_k"))
        self.nrot=int(get("rope.dimension_count"));self.rope_base=float(get("rope.freq_base",10000.0))
        scaling=get("rope.scaling.type","none")
        if scaling not in ("none","linear"):raise ValueError("Unsupported RoPE scaling "+str(scaling))
        self.rope_factor=float(get("rope.scaling.factor",1.0)) if scaling=="linear" else 1.0
        self.attn_scale=float(get("attention.scale",0.0))
        self.route_scale=float(get("expert_weights_scale",1.0)) or 1.0
        self.ple_layer=int(get("ple.layers")[0])
        self.ple_dilation=int(get("ple.ngram_size"))
        if self.h!=2048 or self.hc!=4 or self.ds!=128 or self.hv%self.hk or self.eps<=0 or self.qsa_budget<8:
            raise ValueError("Unsupported Qwen4 geometry")
        self.max_batch=min(512,4096//self.k)
        # Context capacity is distinct from routed workspace width.
        self.max_context=min(self.qsa_budget,2048)
        self.sparse_qsa=False
        self.indexed_cuda=False
        self.pool_kv=False
        self.replay_gdn=False
        self.qsa_query_tile=4
        if self.max_context<8:raise ValueError("Insufficient short-context capacity")
        self.vocab=int(ckpt.tensors["token_embd.weight"].shape[1])
        self.table=PhysicalRows(ckpt.tensors["per_layer_token_embd.weight"])
        self.embedding=PhysicalRows(ckpt.tensors["token_embd.weight"])
        self.ple_hash=PLEHash.from_checkpoint(ckpt,self.table.rows)
        if self.ple_hash.heads*self.table.cols!=self.h:raise ValueError("PLE embedding width mismatch")
        layouts=[entries_for(ckpt,i) for i in range(self.n+1)]
        head_layout=entries_for(ckpt,None)
        self.raw_bytes=sum(x[3] for x in layouts)+head_layout[3]
        self.native_budget=sum(align(x[3],32*MIB) for x in layouts+[head_layout])
        # Model slabs have reclaimable file backing; only tables and one
        # staging slab are required as anonymous CPU memory.
        self.host_bytes=max(x[3] for x in layouts+[head_layout])+self.table.raw.nbytes+self.embedding.raw.nbytes
        free,_=torch.cuda.mem_get_info(device)
        avail=host_available()
        if free<self.native_budget+2*GIB:raise RuntimeError("Insufficient free VRAM for complete packed model + 2 GiB headroom")
        if avail is None or avail<self.host_bytes+8*GIB:raise RuntimeError("Insufficient host RAM for full model and owned PLE/embedding + 8 GiB headroom")
        self.budget={"raw_weight_bytes":self.raw_bytes,"estimated_native_bytes":self.native_budget,
                     "host_bytes":self.host_bytes,"host_available":avail,"driver_free":int(free)}
        if scratch_dir is None:
            import folder_paths
            scratch_dir=folder_paths.get_temp_directory()
        backing=SlabBacking(scratch_dir,self.raw_bytes)
        self.budget.update(backing="native_safetensors_file_slice",scratch_directory=str(backing.directory),
                           scratch_required_bytes=self.raw_bytes,scratch_free_bytes=backing.disk_free)
        self.blocks=torch.nn.ModuleList()
        for i,layout in enumerate(layouts):
            check()
            self.blocks.append(LayerSlab(ckpt,i,layout,backing,tile_experts=tile_experts))
            avail=host_available()
            log.warning("Strata staged file-backed block %s/%s; host available %.2f GiB",i+1,len(layouts),(avail or 0)/GIB)
            if on_assembly:on_assembly(i,backing.bytes,avail)
            if avail is not None and avail<2*GIB:raise RuntimeError("Host memory pressure during slab staging")
        self.head=LayerSlab(ckpt,None,head_layout,backing)
        self.budget["staged_bytes"]=backing.bytes
        # Delay anonymous table allocation until the native GPU owner is admitted.
        self._tables_owned=False

    def own_tables(self,ckpt,check,host_available):
        if self._tables_owned:return
        avail=host_available()
        required=self.table.raw.nbytes+self.embedding.raw.nbytes
        if avail is None or avail<required+4*GIB:
            raise RuntimeError("Insufficient host RAM for PLE and embedding after GPU admission")
        def own(table,label):
            original=table.raw;owned=np.empty_like(original)
            chunk=max(1,64*MIB//table.row_bytes)
            for lo in range(0,table.rows,chunk):
                check();hi=min(table.rows,lo+chunk)
                np.copyto(owned[lo:hi],original[lo:hi])
                if lo//chunk%16==0:
                    cool_sources(ckpt)
                    avail=host_available()
                    log.warning("Strata RAM %s %.2f/%.2f GiB; host available %.2f GiB",label,hi*table.row_bytes/GIB,original.nbytes/GIB,(avail or 0)/GIB)
                    if avail is not None and avail<2*GIB:raise RuntimeError("Host memory pressure during table copy")
            table.raw=owned
            # Do not retain the reader/mmap tensor through the owned table.
            table.tensor=None
        own(self.embedding,"token embedding")
        own(self.table,"PLE")
        cool_sources(ckpt)
        self._tables_owned=True

    def enable_sparse_qsa(self,capacity=8192):
        """Explicit experimental context capacity, with bounded scratch."""
        if not 2048<=capacity<=32768 or capacity%4:
            raise ValueError("QSA capacity must be a multiple of four, 2048..32768")
        for slab in self.blocks:
            if "attn_q.weight" in slab.entries:
                for name in ("indexer.q_proj.weight","indexer.k_proj.weight","indexer.q_norm.weight","indexer.k_norm.weight"):
                    if name not in slab.entries:raise ValueError("Missing QSA tensor "+name)
        self.sparse_qsa=True
        self.max_context=capacity

    def get_dtype(self):return torch.uint8
    def embed(self,tokens):
        if not self._tables_owned:raise RuntimeError("CPU tables not initialized")
        return self.embedding.lookup(tokens).to(self.compute_device)
    def ple_embed(self,tokens,history):
        if not self._tables_owned:raise RuntimeError("CPU tables not initialized")
        ids=self.ple_hash.indices(tokens,history).reshape(-1)
        parts=[self.table.lookup(ids[i:i+4096]) for i in range(0,len(ids),4096)]
        return torch.cat(parts).reshape(len(tokens),self.h).to(self.compute_device)
    def rms(self,x,w,eps):
        if self.mode not in ("strata_q81","strata_i8"):return rms(x,w,eps)
        a=x.reshape(-1,x.shape[-1]).contiguous()
        weights=w.reshape(-1,x.shape[-1]).contiguous()
        out=torch.empty_like(a)
        torch.ops.strata_kitchen.strata_row_rms_out(a,weights,out,eps)
        return out.reshape_as(x)

    def mix(self,v,h,prefix,output=False):
        w=v.plain(prefix+"_norm.weight").view(self.hc,self.h)
        quant=self.mode=="strata_i8" and v.reuse_q81
        codes=None
        down=prefix+("_down.weight" if output else "_down_inject.weight")
        if self.fused_hc:
            norm=torch.empty_like(h)
            if quant and v.slab.entries[down].fmt in ("Q8_0","Q4_0","IQ4_NL"):
                codes=torch.empty(len(h),self.h*self.hc//32*36,device=h.device,dtype=torch.uint8)
                torch.ops.strata_kitchen.hc_norm_quant_out(h.contiguous(),w.contiguous(),norm,codes,self.eps)
            else:
                torch.ops.strata_kitchen.hc_norm_out(h.contiguous(),w.contiguous(),norm,self.eps)
        else:
            norm=self.rms(h,w,self.eps)
        flat=norm.flatten(1)
        if codes is not None:v._q81_source=flat;v._q81_codes=codes
        if output:
            lo=v.linear(prefix+"_down.weight",flat)/self.hc;inject=None
        else:
            both=v.linear(prefix+"_down_inject.weight",flat)/self.hc
            lo,inject=both[:,:-self.hc],both[:,-self.hc:]
        gate=v.linear(prefix+"_up.weight",F.silu(lo)).reshape_as(norm)
        if self.fused_hc:
            mixed=h.new_empty(len(h),self.h)
            if quant:
                codes=torch.empty(len(h),self.h//32*36,device=h.device,dtype=torch.uint8)
                torch.ops.strata_kitchen.hc_mix_quant_out(norm,gate.contiguous(),mixed,codes)
                v._q81_source=mixed;v._q81_codes=codes
            else:
                torch.ops.strata_kitchen.hc_mix_out(norm,gate.contiguous(),mixed)
            return mixed,inject
        return (norm*gate.sigmoid()).mean(1),inject
    def combine(self,h,y,inj):
        if self.fused_hc:
            out=torch.empty_like(h)
            torch.ops.strata_kitchen.hc_combine_out(h.contiguous(),y.contiguous(),inj,out)
            return out
        return h+y[:,None,:]*(2*inj.sigmoid())[:,:,None]
    def _trace_conv(self,state,kind,i,x,w,dilation):
        if state.trace is None:return
        hist=(w.shape[-1]-1)*dilation
        old=getattr(state,kind).get(i)
        if old is None:old=x.new_zeros(hist,x.shape[-1])
        state.trace[kind][i]=(torch.cat((old,x),0),hist)

    def ple(self,v,h,e,state,i):
        key=v.linear("ple_key.weight",e).reshape_as(h)
        value=v.linear("ple_value.weight",e)
        key=self.rms(key,v.plain("ple_norm_key.weight").view(self.hc,self.h),self.eps)
        query=self.rms(h,v.plain("ple_norm_query.weight").view(self.hc,self.h),self.eps)
        if self.mode in ("strata_q81","strata_i8"):
            dot=key.new_empty(key.shape[:-1])
            torch.ops.strata_kitchen.strata_row_dot_out(key.flatten(0,1).contiguous(),query.flatten(0,1).contiguous(),dot)
            dot=dot/sqrt(self.h)
        else:dot=(key*query).sum(-1)/sqrt(self.h)
        gate=(dot.sign()*dot.abs().clamp_min(1e-6).sqrt()).sigmoid()
        gated=value[:,None,:]*gate[:,:,None]
        normalized=self.rms(gated,v.plain("ple_norm_conv.weight").view(self.hc,self.h),self.eps).flatten(1)
        w=v.plain("ple_conv1d.weight")
        self._trace_conv(state,"ple_conv",i,normalized,w,self.ple_dilation)
        conv,state.ple_conv[i]=causal_conv(normalized,w,state.ple_conv.get(i),self.ple_dilation)
        return h+gated+F.silu(conv).reshape_as(h)
    def recurrent(self,v,x,state,i):
        t=len(x)
        qkvz=v.linear("attn_qkv_gate.weight",x)
        channels=self.ds*(2*self.hk+self.hv)
        z=qkvz[:,channels:].reshape(t,self.hv,self.ds)
        qkv=qkvz[:,:channels]
        ba=v.linear("ssm_beta_alpha.weight",x)
        beta,alpha=ba.split(self.hv,dim=-1)
        beta=beta.sigmoid()
        gate=F.softplus(alpha+v.plain("ssm_dt.bias"))*v.plain("ssm_a")
        w=v.plain("ssm_conv1d.weight")
        self._trace_conv(state,"conv",i,qkv,w,1)
        if self.fused_gdn:
            hist=state.conv.get(i)
            width=w.shape[-1]-1
            if hist is None:hist=x.new_zeros(width,qkv.shape[-1])
            q=x.new_empty(t,self.hk,self.ds);k=torch.empty_like(q);val=x.new_empty(t,self.hv,self.ds)
            torch.ops.strata_kitchen.gdn_prepare_out(qkv.contiguous(),w.contiguous(),hist.contiguous(),q,k,val,self.eps)
            joined=torch.cat((hist,qkv),0)
            state.conv[i]=joined[-width:].clone() if width else joined[:0].clone()
        else:
            conv,state.conv[i]=causal_conv(qkv,w,state.conv.get(i))
            q,k,val=F.silu(conv).split((self.hk*self.ds,self.hk*self.ds,self.hv*self.ds),dim=-1)
            q=q.reshape(t,self.hk,self.ds);k=k.reshape_as(q);val=val.reshape(t,self.hv,self.ds)
            q=q*torch.rsqrt(q.square().sum(-1,keepdim=True)+self.eps)
            k=k*torch.rsqrt(k.square().sum(-1,keepdim=True)+self.eps)
        if not state.delta:state.gdn_transposed=(self.mode=='strata_i8' and self.gdn_mode=='window')
        if i not in state.delta:state.delta[i]=x.new_zeros(self.ds,self.hv,self.ds)
        out=torch.empty_like(val)
        if state.trace is not None and self.replay_gdn:
            q,k,val,gate,beta=(a.contiguous() for a in (q,k,val,gate,beta))
            torch.ops.strata_kitchen.gdn_verify_out(state.delta[i],q,k,val,gate,beta,out,state.gdn_transposed)
            # No recurrent state is advanced until the accepted count exists.
            # Save compact, weight-independent inputs; never a native pointer.
            state.trace.setdefault("gdn_replay",{})[i]=(k,val,gate,beta)
        elif self.gdn_mode=="window" or state.trace is not None:
            trace=x.new_empty((t-1 if state.trace is not None else 0,*state.delta[i].shape))
            torch.ops.strata_kitchen.gdn_window_out(state.delta[i],q.contiguous(),k.contiguous(),val.contiguous(),
                gate.contiguous(),beta.contiguous(),out,trace,False,False,state.gdn_transposed)
            if state.trace is not None:state.trace["delta"][i]=trace
        else:
            for j in range(t):
                gdn_step_out(state.delta[i],q[j].contiguous(),k[j].contiguous(),val[j].contiguous(),
                             gate[j].contiguous(),beta[j].contiguous(),out[j],pairing="tiled",backend="strata")
        if self.fused_gdn:
            finished=torch.empty_like(out)
            if self.mode=="strata_i8" and v.reuse_q81:
                qcodes=torch.empty(t,self.hv*self.ds//32*36,device=x.device,dtype=torch.uint8)
                torch.ops.strata_kitchen.gdn_finish_quant_out(out,z.contiguous(),v.plain("ssm_norm.weight").contiguous(),finished,qcodes,self.eps)
                flat=finished.flatten(1)
                v._q81_source=flat;v._q81_codes=qcodes
                return v.linear("ssm_out.weight",flat)
            torch.ops.strata_kitchen.gdn_finish_out(out,z.contiguous(),v.plain("ssm_norm.weight").contiguous(),finished,self.eps)
            out=finished
        else:out=self.rms(out,v.plain("ssm_norm.weight"),self.eps)*z.sigmoid()
        return v.linear("ssm_out.weight",out.flatten(1))
    def attention(self,v,x,state,i,positions,rope=None):
        t=len(x)
        dim=v.plain("attn_q_norm.weight").numel()
        q=v.linear("attn_q.weight",x).reshape(t,-1,2,dim)
        q,gate=q[:,:,0,:],q[:,:,1,:]
        k=v.linear("attn_k.weight",x).reshape(t,-1,dim)
        val=v.linear("attn_v.weight",x).reshape_as(k)
        q=text_rope(self.rms(q,v.plain("attn_q_norm.weight"),self.eps),positions,self.nrot,self.rope_base,self.rope_factor,rope)
        k=text_rope(self.rms(k,v.plain("attn_k_norm.weight"),self.eps),positions,self.nrot,self.rope_base,self.rope_factor,rope)
        if self.pool_kv:
            from .kv_cache import KVCache
            if i not in state.kv_pools:
                state.kv_pools[i]=KVCache.create(k,val,self.max_context)
                k,val=state.kv_pools[i].views()
            else:k,val=state.kv_pools[i].append(k,val)
        elif i in state.kv:
            oldk,oldv=state.kv[i];k=torch.cat((oldk,k),0);val=torch.cat((oldv,val),0)
        state.kv[i]=(k,val)
        if len(k)>self.max_context:raise RuntimeError("Context exceeds all-visible QSA envelope")
        if q.shape[1]%k.shape[1]:raise ValueError("Invalid GQA head ratio")
        ratio=q.shape[1]//k.shape[1]
        # Track index keys even while below budget, so crossing the sparse
        # threshold later never loses earlier groups.
        if self.sparse_qsa:
            from .qsa import append_index,sparse_attention
            raw=v.linear("indexer.k_proj.weight",x)
            iw=v.plain("indexer.k_norm.weight")
            def pool_norm(mean,pos):
                return text_rope(self.rms(mean,iw,self.eps)[:,None,:],pos,self.nrot,self.rope_base,self.rope_factor)[:,0,:]
            origin=state.position+len(x)-len(k)
            state.index[i]=append_index(state.index.get(i),raw,pool_norm,origin)
            if len(k)//4>self.qsa_budget//4:
                qi=v.linear("indexer.q_proj.weight",x).reshape(t,-1,raw.shape[-1])
                qi=text_rope(self.rms(qi,v.plain("indexer.q_norm.weight"),self.eps),positions,self.nrot,self.rope_base,self.rope_factor,rope)
                y=sparse_attention(q,k,val,qi,state.index[i][1],self.qsa_budget,self.attn_scale or dim**-0.5,self.qsa_query_tile,self.indexed_cuda)
                return v.linear("attn_output.weight",(y*gate.sigmoid()).flatten(1))
        if len(k)//4>self.qsa_budget//4:
            raise RuntimeError("Sparse QSA must be enabled above attention budget")
        # Quantization amplifies tiny differences between SDPA backends and
        # between masked graph buckets and unmasked eager decode. Use the
        # same native FP32-query split-K implementation in both paths.
        if self.mode in ("strata_q81","strata_i8") and self.indexed_cuda:
            from .qsa import all_visible_indexed
            slots=positions-(state.position+t-len(k))
            y=all_visible_indexed(q,k,val,slots,len(k),self.attn_scale or dim**-0.5)
            return v.linear("attn_output.weight",(y*gate.sigmoid()).flatten(1))
        # SDPA requires matching dtypes. Keep FP16 cache resident, convert
        # only the query for the dense path; sparse CUDA keeps FP32 queries.
        q=q.to(k.dtype)
        mask=None if self.runtime_optimized and t==1 else causal_mask(positions,len(k))
        if self.attention_mode=="gqa":
            y=F.scaled_dot_product_attention(q.transpose(0,1)[None],k.transpose(0,1)[None],
                val.transpose(0,1)[None],attn_mask=mask,dropout_p=0.0,scale=self.attn_scale or dim**-0.5,
                enable_gqa=True)[0].transpose(0,1)
        else:
            y=F.scaled_dot_product_attention(q.transpose(0,1)[None],k.repeat_interleave(ratio,1).transpose(0,1)[None],
                        val.repeat_interleave(ratio,1).transpose(0,1)[None],attn_mask=mask,dropout_p=0.0,
                        scale=self.attn_scale or dim**-0.5)[0].transpose(0,1)
        return v.linear("attn_output.weight",(y.float()*gate.sigmoid()).flatten(1))
    def ffn(self,v,x):
        if self.strata_router and len(x)<=16:
            a=x.contiguous()
            gate=v.plain("ffn_gate_inp.weight")
            sgw=v.plain("ffn_gate_inp_shexp.weight")
            if gate.data_ptr()%16 or sgw.data_ptr()%16:
                gate=gate.clone();sgw=sgw.clone()
            logits=a.new_empty(len(a),256);sg=a.new_empty(len(a))
            ids=torch.empty((len(a),self.k),device=a.device,dtype=torch.long)
            score=a.new_empty(len(a),self.k);ctr=torch.empty(len(a),device=a.device,dtype=torch.int32)
            torch.ops.strata_kitchen.strata_route_out(gate,a,sgw,logits,sg,ids,score,ctr,self.route_scale)
            routed=v.expert(a,ids,score)
            shared=v.shared_expert(a)
            return routed+shared*sg.sigmoid()[:,None]
        logits=v.linear("ffn_gate_inp.weight",x)
        if self.fast_routing:
            score,ids=logits.topk(self.k,dim=-1)
            score=score.softmax(-1)*self.route_scale
        else:
            score,ids=logits.softmax(-1).topk(self.k,dim=-1)
            score=score/score.sum(-1,keepdim=True)*self.route_scale
        routed=v.expert(x,ids,score)
        shared=v.shared_expert(x)
        return routed+shared*v.linear("ffn_gate_inp_shexp.weight",x).sigmoid()[:,None]
    def _mark(self,label):
        if self.profile_callback is not None:self.profile_callback(label)

    def _block_view(self,v,h,state,i,positions,ple=None,rope=None):
        """Execute with an already acquired native slab; no lease escapes."""
        v.native_bf16=self.strata_router;v.tensorcore_q8=self.tensorcore_q8;v.native_verify_moe=self.native_verify_moe
        if ple is not None:
            h=self.ple(v,h,ple,state,i)
            self._mark("ple_done")
        x,inj=self.mix(v,h,"hc_attn")
        self._mark("hc_attn_done")
        y=self.recurrent(v,x,state,i) if "attn_qkv_gate.weight" in v.slab.entries else self.attention(v,x,state,i,positions,rope)
        h=self.combine(h,y,inj)
        self._mark("attention_done")
        x,inj=self.mix(v,h,"hc_ffn")
        self._mark("hc_ffn_done")
        h=self.combine(h,self.ffn(v,x),inj)
        self._mark("ffn_done")
        return h

    def block(self,slab,h,state,i,positions,ple=None,rope=None):
        import comfy.ops as ops
        self._mark("lease_begin")
        with ops.CastBiasWeightContext(slab.bank,input=None,dtype=torch.uint8,device=h.device,bias_dtype=torch.uint8,offloadable=True) as (raw,bias):
            if bias is not None or raw.device!=h.device:raise RuntimeError("Invalid layer slab lease")
            self._mark("lease_acquired")
            v=SlabView(slab,raw,self.mode,self.dense_tile,self.runtime_optimized,state if self.reuse_workspace else None)
            h=self._block_view(v,h,state,i,positions,ple,rope)
            del v,raw
        self._mark("lease_released")
        return h
    def logits(self,h,mtp=False):
        import comfy.ops as ops
        slab=self.blocks[-1] if mtp else self.head
        with ops.CastBiasWeightContext(slab.bank,input=None,dtype=torch.uint8,device=h.device,bias_dtype=torch.uint8,offloadable=True) as (raw,bias):
            if bias is not None or raw.device!=h.device:raise RuntimeError("Invalid output mixer lease")
            v=SlabView(slab,raw,self.mode,self.dense_tile)
            v.native_bf16=self.strata_router;v.tensorcore_q8=self.tensorcore_q8;v.native_verify_moe=self.native_verify_moe
            x,_=self.mix(v,h,"nextn.hc_head" if mtp else "output_hc",output=True)
            if not mtp:out=v.linear("output.weight",x)
            del v,raw
        if mtp:
            with ops.CastBiasWeightContext(self.head.bank,input=None,dtype=torch.uint8,device=h.device,bias_dtype=torch.uint8,offloadable=True) as (raw,bias):
                if bias is not None or raw.device!=h.device:raise RuntimeError("Invalid shared output lease")
                v=SlabView(self.head,raw,self.mode,self.dense_tile);out=v.linear("output.weight",x);del v,raw
        return out
    def forward(self,tokens,state,check=lambda:None,all_logits=False,on_layer=None,skip_logits=False):
        if not state.valid or not tokens or len(tokens)>self.max_batch or state.position+len(tokens)>self.max_context or any(t<0 or t>=self.vocab for t in tokens):raise ValueError("Invalid request or short-context limit")
        # Invalidate until the whole operation commits; never reuse state on failure.
        state.valid=False
        self._mark("embedding_begin")
        e=self.ple_embed(tokens,state.tokens)
        h=self.embed(tokens)[:,None,:].expand(-1,self.hc,-1).contiguous()
        self._mark("embedding_done")
        pos=torch.arange(state.position,state.position+len(tokens),device=h.device)
        rope=rope_factors(pos,self.nrot,self.rope_base,self.rope_factor) if self.runtime_optimized else None
        for i,slab in enumerate(self.blocks[:-1]):
            check()
            try:h=self.block(slab,h,state,i,pos,e if i==self.ple_layer else None,rope)
            except Exception as exc:raise RuntimeError(f"Base layer {i}: {exc}") from exc
            if on_layer is not None:on_layer(i,h)
        self._mark("head_begin")
        logits=None if skip_logits else self.logits(h if all_logits else h[-1:])
        self._mark("head_done")
        state.position+=len(tokens);state.tokens=(state.tokens+list(tokens))[-self.ple_hash.ngram+1:]
        state.valid=True
        return logits,h
    def seed_draft(self,tokens,previous_hidden,state,check=lambda:None):
        """Populate the draft cache without projecting unused vocabulary logits."""
        self.draft(tokens,previous_hidden,state,check,seed_only=self.runtime_optimized)

    def draft(self,tokens,previous_hidden,state,check=lambda:None,all_logits=False,seed_only=False):
        import comfy.ops as ops
        if not state.valid or not tokens or len(tokens)>self.max_batch or state.position+len(tokens)>self.max_context or previous_hidden.shape!=(len(tokens),self.hc,self.h):raise ValueError("Invalid MTP request")
        if seed_only and all_logits:raise ValueError("Seed-only draft cannot return logits")
        state.valid=False
        slab=self.blocks[-1];e=self.embed(tokens)
        pos=torch.arange(state.position,state.position+len(tokens),device=e.device)
        rope=rope_factors(pos,self.nrot,self.rope_base,self.rope_factor) if self.runtime_optimized else None
        with ops.CastBiasWeightContext(slab.bank,input=None,dtype=torch.uint8,device=e.device,bias_dtype=torch.uint8,offloadable=True) as (raw,bias):
            if bias is not None or raw.device!=e.device:raise RuntimeError("Invalid MTP input lease")
            v=SlabView(slab,raw,self.mode,self.dense_tile,self.runtime_optimized,state if self.reuse_workspace else None)
            v.native_bf16=self.strata_router;v.tensorcore_q8=self.tensorcore_q8;v.native_verify_moe=self.native_verify_moe
            hn=self.rms(previous_hidden.flatten(1),v.plain("nextn.hnorm.weight"),self.eps).reshape_as(previous_hidden)
            en=self.rms(e,v.plain("nextn.enorm.weight"),self.eps)[:,None,:].expand_as(hn)
            h=v.linear("nextn.eh_proj.weight",torch.cat((en,hn),dim=-1))
            if self.runtime_optimized:
                check()
                h=self._block_view(v,h,state,self.n,pos,rope=rope)
                if not seed_only:
                    x,_=self.mix(v,h if all_logits else h[-1:],"nextn.hc_head",output=True)
            del v,raw
        if not self.runtime_optimized:
            check();h=self.block(slab,h,state,self.n,pos)
            out=None if seed_only else self.logits(h if all_logits else h[-1:],mtp=True)
        elif seed_only:
            out=None
        else:
            # Never overlap draft and output weight leases. x owns its storage.
            with ops.CastBiasWeightContext(self.head.bank,input=None,dtype=torch.uint8,device=e.device,bias_dtype=torch.uint8,offloadable=True) as (raw,bias):
                if bias is not None or raw.device!=e.device:raise RuntimeError("Invalid shared output lease")
                v=SlabView(self.head,raw,self.mode,self.dense_tile,True)
                out=v.linear("output.weight",x)
                del v,raw
        state.position+=len(tokens);state.valid=True
        return out,h
