import numpy as np
from strata_kitchen.q8_layout import pack_q8_planes

def test_q8_planes_lossless():
    rows,cols=64,1024
    src=np.random.default_rng(5).integers(0,256,(rows,cols//32,34),dtype=np.uint8)
    dst=np.empty(src.size,dtype=np.uint8)
    pack_q8_planes(src,dst,rows,cols)
    restored=np.empty_like(src).reshape(rows//16,16,cols//32,34)
    restored[...,2:]=dst[:rows*cols].reshape(rows//16,cols//32,16,32).transpose(0,2,1,3)
    restored[...,:2]=dst[rows*cols:].reshape(rows//16,cols//32,16,2).transpose(0,2,1,3)
    assert np.array_equal(src,restored.reshape(src.shape))
