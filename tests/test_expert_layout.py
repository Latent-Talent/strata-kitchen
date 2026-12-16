import numpy as np
import pytest
from strata_kitchen.expert_layout import pack_expert_tiles

@pytest.mark.parametrize("size",[136,144])
def test_expert_layout_roundtrip(size):
    e,r,c=3,64,1024
    a=np.random.default_rng(7).integers(0,256,(e,r//16,16,c//256,size),dtype=np.uint8)
    b=np.empty((e,r//16,c//256,16,size),dtype=np.uint8)
    pack_expert_tiles(a,b,e,r,c,size)
    assert np.array_equal(a,b.transpose(0,1,3,2,4))
