"""Read actual GGUF expert matrices without requantization or full model expansion.

GGUF dimensions are fastest-first [in,out,expert]. ReaderTensor.data is
reversed NumPy storage. Only plain supported GGML block formats are admitted.
"""
from collections import Counter
from pathlib import Path
import re
import hashlib
import numpy as np
import torch

from .packed import BLOCK_BYTES
from .routed import ExpertSpec

SPLIT = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
GATE = re.compile(r"^blk\.(\d+)\.ffn_(?:gate_exps|gate_up_exps|down_exps|gate_inp)\.weight$")
SUPPORTED_ARCHITECTURES = frozenset(("qwen4_moe", "qwen4exp"))


def split_paths(path):
    path = Path(path).expanduser().absolute()
    if not path.is_file() or path.suffix.lower() != ".gguf":
        raise ValueError("Select a local .gguf checkpoint")
    m = SPLIT.fullmatch(path.name)
    if not m:
        return [path]
    prefix, first, count = m.groups()
    count = int(count)
    if not 1 <= int(first) <= count <= 128:
        raise ValueError("Invalid split filename")
    paths=[path.parent / f"{prefix}-{i:05d}-of-{count:05d}.gguf" for i in range(1,count+1)]
    for shard in paths:
        if not shard.is_file():raise FileNotFoundError(str(shard))
    return paths


def metadata(reader, key, default=None):
    field = reader.fields.get(key)
    if field is None:
        return default
    if hasattr(field, "contents"):
        return field.contents()
    # Compatibility with older gguf-py scalar ReaderField API.
    if field.types[0].name == "STRING":
        return field.parts[field.data[0]].tobytes().decode("utf-8")
    return field.parts[field.data[0]].reshape(-1)[0].item()


def raw_rows(tensor, rows, row_bytes):
    data = tensor.data
    if data.dtype != np.uint8 or not data.flags.c_contiguous or data.nbytes != rows*row_bytes:
        raise ValueError("Unexpected packed byte storage: " + tensor.name)
    return data.reshape(rows, row_bytes)


def spec_for(tensors, layer):
    prefix = f"blk.{layer}."
    g, u, d, router = (tensors[prefix+s] for s in
        ("ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight","ffn_gate_inp.weight"))
    gs, us, ds = (tuple(map(int,v.shape)) for v in (g,u,d))
    if len(gs)!=3 or gs!=us:
        raise ValueError("Gate/up shape mismatch")
    h,f,e=gs
    if ds!=(f,h,e) or tuple(map(int,router.shape))!=(h,e):
        raise ValueError("Down/router shape mismatch")
    gt,ut,dt=(v.tensor_type.name for v in (g,u,d))
    if gt!=ut or gt not in BLOCK_BYTES or dt not in BLOCK_BYTES:
        raise ValueError(f"Unsupported gate/up/down formats {gt}/{ut}/{dt}")
    if router.tensor_type.name!="F32" or router.data.dtype!=np.float32:
        raise ValueError("Expected F32 Qwen4 router")
    spec=ExpertSpec(e,h,f,gt,dt)
    for tensor,rows,rb in ((g,e*f,spec.gu.row_bytes),(u,e*f,spec.gu.row_bytes),(d,e*h,spec.down.row_bytes)):
        raw_rows(tensor,rows,rb)
    if router.data.shape!=(e,h):
        raise ValueError("Unexpected router storage order")
    return spec,(g,u,d,router)


def pack_layer(tensors, layer):
    spec,(g,u,d,router)=spec_for(tensors,layer)
    # One CPU allocation, row copies directly from mmap. Gate/up/down
    # remain in original GGML quantization; no full dense expansion.
    bank=torch.empty((spec.experts,spec.stride),dtype=torch.uint8)
    a=bank.numpy()
    for tensor,rows,rb,lo,hi in (
        (g,spec.intermediate,spec.gu.row_bytes,0,spec.up_offset),
        (u,spec.intermediate,spec.gu.row_bytes,spec.up_offset,spec.down_offset),
        (d,spec.hidden,spec.down.row_bytes,spec.down_offset,spec.stride)):
        src=raw_rows(tensor,spec.experts*rows,rb).reshape(spec.experts,-1)
        np.copyto(a[:,lo:hi],src)
        if not np.array_equal(a[:,lo:hi],src):
            raise RuntimeError("Packed copy changed source bytes")
    router=torch.from_numpy(np.array(router.data,copy=True))
    return spec,bank,router,hashlib.sha256(memoryview(a)).hexdigest()


class Checkpoint:
    def __init__(self,path):
        try:
            from gguf import GGUFReader
        except ImportError as exc:
            raise RuntimeError("Install gguf in the existing ComfyUI venv (python -m pip install gguf)") from exc
        self.paths=split_paths(path)
        self.readers=[GGUFReader(str(p),mode="r") for p in self.paths]
        self.tensors={}
        self.files=[]
        arches=set()
        for i,(p,reader) in enumerate(zip(self.paths,self.readers)):
            arch=metadata(reader,"general.architecture")
            if arch is not None:arches.add(arch)
            if len(self.paths)>1:
                if int(metadata(reader,"split.no",-1))!=i or int(metadata(reader,"split.count",-1))!=len(self.paths):
                    raise ValueError("Split metadata does not match filenames")
            self.files.append({"name":p.name,"bytes":p.stat().st_size,"tensors":len(reader.tensors),
                               "architecture":arch})
            for t in reader.tensors:
                if t.name in self.tensors:
                    raise ValueError("Duplicate tensor across shards: "+t.name)
                self.tensors[t.name]=t
        if len(arches)!=1 or not arches.issubset(SUPPORTED_ARCHITECTURES):
            raise ValueError(f"Expected one Qwen4 architecture ({sorted(SUPPORTED_ARCHITECTURES)}), found {sorted(arches)}")
        self.architecture=next(iter(arches))
        first=self.readers[0]
        if metadata(first,"general.architecture")!=self.architecture:
            raise ValueError("Missing architecture in first GGUF shard")
        total=metadata(first,"split.tensors.count")
        if total is not None and int(total)!=len(self.tensors):
            raise ValueError("Incomplete split tensor count")
        self.name=metadata(first,"general.name","")
        prefix=self.architecture+"."
        self.total_block_count=int(metadata(first,prefix+"block_count",0))
        self.nextn_predict_layers=int(metadata(first,prefix+"nextn_predict_layers",0))
        self.top_k=int(metadata(first,prefix+"expert_used_count",0))
        if self.total_block_count<=0 or not 0<=self.nextn_predict_layers<self.total_block_count:
            raise ValueError("Invalid architecture block_count / nextn_predict_layers")
        if not 1<=self.top_k<=15:
            raise ValueError("Missing or unsupported architecture expert_used_count")
        # llama.cpp qwen4exp stores appended next-n blocks in block_count.
        self.block_count=self.total_block_count-self.nextn_predict_layers
        self.layers=[]
        for i in sorted({int(m.group(1)) for name in self.tensors if (m:=GATE.fullmatch(name))}):
            item={"layer":i,"role":"base" if i<self.block_count else "mtp" if i<self.total_block_count else "extra"}
            try:
                spec,_=spec_for(self.tensors,i)
                item.update(status="supported",experts=spec.experts,hidden=spec.hidden,
                            intermediate=spec.intermediate,gate_up=spec.gate_up_format,down=spec.down_format,
                            packed_bytes=spec.experts*spec.stride)
            except (ValueError,KeyError) as exc:
                item.update(status="unsupported",reason=str(exc))
            self.layers.append(item)

    def inventory(self):
        return {"files":self.files,"architecture":self.architecture,"name":self.name,"block_count":self.block_count,
                "total_block_count":self.total_block_count,"nextn_predict_layers":self.nextn_predict_layers,
                "top_k":self.top_k,"tensor_count":len(self.tensors),
                "tensor_types":dict(Counter(t.tensor_type.name for t in self.tensors.values())),
                "layers":self.layers,
                "tensor_inventory":[{"name":t.name,"format":t.tensor_type.name,"shape":list(map(int,t.shape)),"bytes":int(t.data.nbytes)} for t in self.tensors.values()],
                "ple_tensors":[n for n in self.tensors if "per_layer" in n or "ple" in n],
                "mtp_candidate_tensors":[n for n in self.tensors if "mtp" in n or "nextn" in n or
                    ((m:=re.match(r"blk\.(\d+)\.",n)) and self.block_count<=int(m.group(1))<self.total_block_count)]}

    def select(self,selection):
        supported=[v["layer"] for v in self.layers if v["status"]=="supported" and
                   v["role"]=="base"]
        if selection.strip()=="auto":
            return list(dict.fromkeys([supported[0],supported[len(supported)//2],supported[-1]])) if supported else []
        chosen=list(dict.fromkeys(int(v.strip()) for v in selection.split(",")))
        if len(chosen)>8 or not chosen or any(i not in supported for i in chosen):
            raise ValueError("Select up to eight supported base layer indices")
        return chosen


def check_gguf_decode(tensors,layer,bank,spec):
    """Independent gguf-py decode oracle for rows sampled across all projections."""
    from gguf.quants import dequantize as gguf_decode
    from .packed import PackedSpec,dequantize
    _,(g,u,d,_)=spec_for(tensors,layer)
    results=[]
    for tensor,rows,cols,fmt,start in (
        (g,spec.intermediate,spec.hidden,spec.gate_up_format,0),
        (u,spec.intermediate,spec.hidden,spec.gate_up_format,spec.up_offset),
        (d,spec.hidden,spec.intermediate,spec.down_format,spec.down_offset)):
        row_spec=PackedSpec(fmt,1,cols)
        rb=row_spec.row_bytes
        source=raw_rows(tensor,spec.experts*rows,rb).reshape(spec.experts,rows,rb)
        max_error=0.0
        for e in sorted({0,spec.experts//2,spec.experts-1}):
            for row in sorted({0,rows//2,rows-1}):
                raw=bank[e,start+row*rb:start+(row+1)*rb].view(1,rb)
                ref=torch.from_numpy(np.array(gguf_decode(source[e,row:row+1],tensor.tensor_type),copy=True)).reshape(1,cols)
                actual=dequantize(raw,row_spec)
                torch.testing.assert_close(actual,ref,atol=1e-7,rtol=2e-6)
                max_error=max(max_error,(actual-ref).abs().max().item())
        results.append({"tensor":tensor.name,"sampled_rows":len({0,spec.experts//2,spec.experts-1})*len({0,rows//2,rows-1}),"max_absolute_error":max_error})
    return results
