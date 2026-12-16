"""Lossless 16-output-row expert tiles, K256-major within each tile.

Each IQ4_XS or Q4_0 superblock is preserved byte-for-byte. The tile
places adjacent output rows' same K block together for INT8 MMA.
No additional weight storage or expanded expert matrix.
"""
import numpy as np

def pack_expert_tiles(source,dest,experts,rows,cols,block_bytes):
    if experts<1 or rows<16 or rows%16 or cols<256 or cols%256 or block_bytes not in (136,144):
        raise ValueError("Unsupported tiled expert geometry")
    nb=cols//256
    a=np.asarray(source,dtype=np.uint8).reshape(experts,rows//16,16,nb,block_bytes)
    b=np.asarray(dest,dtype=np.uint8).reshape(experts,rows//16,nb,16,block_bytes)
    if np.shares_memory(a,b):raise ValueError("Expert packing requires separate source and destination")
    np.copyto(b,a.transpose(0,1,3,2,4))
    if not np.array_equal(b,a.transpose(0,1,3,2,4)):
        raise RuntimeError("Expert tile copy mismatch")
