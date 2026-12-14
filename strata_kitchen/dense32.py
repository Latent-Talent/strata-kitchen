"""Direct packed dense projection with optional caller-owned Q8_1 codes."""
import torch
from .ops import extension_available
from .checkpoint_rows import decode_rows,ROW_BYTES
from .q81 import q81_out

FORMATS=("Q8_0","Q4_0","IQ4_NL")

def dense_out(raw,x,out,fmt,q=None):
    if fmt not in FORMATS:raise ValueError("Unsupported dense format")
    if not extension_available("dense32_out"):raise RuntimeError("Rebuild packed dense extension")
    torch.ops.strata_kitchen.dense32_out(raw,x,out,q,FORMATS.index(fmt))
    return out

class PackedDense(torch.nn.Module):
    """Explicit native leased packed linear; no bias, no persistent scratch."""
    def __init__(self,raw,cols,fmt):
        super().__init__()
        import comfy.ops as ops
        if fmt not in FORMATS or raw.device.type!="cpu" or raw.dtype!=torch.uint8 or raw.ndim!=2 or not raw.is_contiguous() or cols%32 or raw.shape[1]!=cols//32*ROW_BYTES[fmt]:
            raise ValueError("Invalid packed dense weight")
        self.cols,self.rows,self.fmt=cols,raw.shape[0],fmt
        self.bank=ops.manual_cast.Linear(raw.shape[1],raw.shape[0],bias=False,device="cpu",dtype=torch.uint8)
        self.bank.weight=torch.nn.Parameter(raw,requires_grad=False)

    @torch.no_grad()
    def forward(self,x,quantized=False):
        import comfy.ops as ops
        if not x.is_cuda or x.ndim!=2 or x.shape[1]!=self.cols:
            raise ValueError("Expected CUDA input matrix")
        a=x.float().contiguous()
        out=torch.empty((a.shape[0],self.rows),device=a.device,dtype=torch.float32)
        q=None
        if quantized:
            q=torch.empty((a.shape[0],self.cols//32*36),device=a.device,dtype=torch.uint8)
            q81_out(a,q)
        with ops.CastBiasWeightContext(self.bank,input=None,dtype=torch.uint8,device=x.device,bias_dtype=torch.uint8,offloadable=True) as (weight,bias):
            if bias is not None or weight.device!=x.device:raise RuntimeError("Invalid packed dense lease")
            dense_out(weight,a,out,self.fmt,q)
            del weight
        return out
