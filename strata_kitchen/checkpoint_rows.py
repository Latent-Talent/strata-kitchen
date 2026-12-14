"""Bounded physical GGUF row reads for dense/MTP and CPU PLE integration.

Block formats follow ggml/Strata's GGUF definitions. No complete table decode.
Physical row indices are NOT Qwen4 PLE n-gram hashes or token IDs.
"""
import numpy as np
import torch
from .packed_tables import IQ4_VALUES

ROW_BYTES={"Q4_0":18,"IQ4_NL":18,"Q8_0":34}

def decode_rows(raw,fmt):
    if fmt not in ROW_BYTES or raw.dtype!=torch.uint8 or raw.ndim!=2 or not raw.is_contiguous() or raw.shape[1]%ROW_BYTES[fmt]:
        raise ValueError("Invalid 32-value packed rows")
    b=raw.reshape(raw.shape[0],-1,ROW_BYTES[fmt])
    d=b[...,:2].contiguous().view(torch.float16).float()
    if fmt=="Q8_0":
        q=b[...,2:].contiguous().view(torch.int8).float()
    else:
        q=b[...,2:]
        q=torch.cat((q&15,q>>4),dim=-1)
        if fmt=="Q4_0":q=q.float()-8
        else:q=torch.tensor(IQ4_VALUES,dtype=torch.float32,device=raw.device)[q.long()]
    return (d*q).reshape(raw.shape[0],-1)

class PhysicalRows:
    def __init__(self,tensor):
        self.tensor=tensor
        self.format=tensor.tensor_type.name
        shape=tuple(map(int,tensor.shape))
        if self.format not in ROW_BYTES or len(shape)<2 or shape[0]<32 or shape[0]%32 or any(s<1 for s in shape):
            raise ValueError("Unsupported GGUF row geometry: "+tensor.name)
        self.cols=shape[0]
        self.rows=int(tensor.n_elements)//self.cols
        self.row_bytes=self.cols//32*ROW_BYTES[self.format]
        if tensor.data.dtype!=np.uint8 or not tensor.data.flags.c_contiguous or tensor.data.nbytes!=self.rows*self.row_bytes:
            raise ValueError("Unexpected GGUF row byte storage")
        self.raw=tensor.data.reshape(self.rows,self.row_bytes)

    def gather(self,indices):
        ids=np.asarray(indices,dtype=np.int64)
        if ids.ndim!=1 or not 1<=len(ids)<=4096 or np.any(ids<0) or np.any(ids>=self.rows):
            raise ValueError("Invalid physical row indices")
        return torch.from_numpy(np.ascontiguousarray(self.raw[ids]))

    def lookup(self,indices):
        return decode_rows(self.gather(indices),self.format)
