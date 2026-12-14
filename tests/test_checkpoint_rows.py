import numpy as np
import pytest
import torch
from types import SimpleNamespace
from strata_kitchen.checkpoint_rows import decode_rows,PhysicalRows

@pytest.mark.parametrize("fmt,rb", [("Q4_0",18),("IQ4_NL",18),("Q8_0",34)])
def test_known_rows(fmt,rb):
    a=torch.zeros(2,rb,dtype=torch.uint8)
    a[:,:2]=torch.tensor([0,60],dtype=torch.uint8) # FP16 1
    if fmt=="Q8_0":
        a[:,2:]=255
        expected=[-1.]*32
    else:
        a[:,2:]=0xF0
        expected=([-8.]*16+[7.]*16) if fmt=="Q4_0" else ([-127.]*16+[113.]*16)
    assert decode_rows(a,fmt)[0].tolist()==expected
    t=SimpleNamespace(name="test",tensor_type=SimpleNamespace(name=fmt),
                      shape=(32,2),n_elements=64,data=a.numpy())
    reader=PhysicalRows(t)
    assert torch.equal(reader.gather([1,0,1]),a[[1,0,1]])
    assert reader.lookup([1]).shape==(1,32)
    with pytest.raises(ValueError):reader.gather([-1])
    with pytest.raises(ValueError):reader.gather([2])

@pytest.mark.parametrize("fmt,rb",[("Q4_0",18),("IQ4_NL",18),("Q8_0",34)])
def test_gguf_oracle(fmt,rb):
    gguf=pytest.importorskip("gguf")
    from gguf.quants import dequantize
    a=torch.randint(0,256,(7,4*rb),dtype=torch.uint8,generator=torch.Generator().manual_seed(7))
    b=a.view(7,4,rb)
    b[...,:2]=torch.tensor([0,60],dtype=torch.uint8)
    expected=torch.from_numpy(np.array(dequantize(a.numpy(),getattr(gguf.GGMLQuantizationType,fmt)),copy=True))
    torch.testing.assert_close(decode_rows(a,fmt),expected,rtol=0,atol=0)
