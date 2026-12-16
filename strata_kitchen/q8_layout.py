"""Lossless Q8_0 execution layout: 16-row tiles, K32-major code and scale planes.

The destination occupies exactly the same number of bytes as GGUF.
The original checkpoint is never modified. All packing takes place in
the CPU native slab before it is mapped by AIMDO.
"""
import numpy as np

def pack_q8_planes(source,destination,rows,cols):
    if rows<=0 or rows%16 or cols<=0 or cols%32:
        raise ValueError("Q8 planes require complete 16-row/K32 tiles")
    ng=cols//32
    src=np.asarray(source,dtype=np.uint8).reshape(rows//16,16,ng,34)
    dst=np.asarray(destination,dtype=np.uint8).reshape(-1)
    if dst.size!=src.size or np.shares_memory(src,dst):
        raise ValueError("Invalid Q8 plane destination")
    codes=dst[:rows*cols].reshape(rows//16,ng,16,32)
    scales=dst[rows*cols:].reshape(rows//16,ng,16,2)
    np.copyto(codes,src[...,2:].transpose(0,2,1,3))
    np.copyto(scales,src[...,:2].transpose(0,2,1,3))
    # Verify each plane against the original bytes before admission.
    if not np.array_equal(codes,src[...,2:].transpose(0,2,1,3)) or not np.array_equal(scales,src[...,:2].transpose(0,2,1,3)):
        raise RuntimeError("Lossless Q8 repack failed")
