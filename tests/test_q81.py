import torch
import pytest
from strata_kitchen.q81 import quantize_reference,dequantize_q81

def test_zero():
    q=quantize_reference(torch.zeros(2,64))
    assert q.shape==(2,72) and not q.any()
    assert not dequantize_q81(q).any()

def test_signed_rounding():
    x=torch.zeros(1,32)
    x[0,:5]=torch.tensor([127.,0.5,-0.5,1.5,-1.5])
    q=quantize_reference(x)
    assert q[0,:2].contiguous().view(torch.float16).item()==1
    assert q[0,4:9].view(torch.int8).tolist()==[127,1,-1,2,-2]
    assert q[0,2:4].contiguous().view(torch.float16).item()==127

def test_clamped_sum():
    q=quantize_reference(torch.full((1,32),10000.))
    assert q[0,2:4].contiguous().view(torch.float16).item()==65504
    assert q[0,4:].view(torch.int8).tolist()==[127]*32

def test_nonfinite():
    x=torch.ones(1,32)
    x[0,0]=float("inf")
    q=quantize_reference(x)
    assert torch.isnan(q[0,:4].contiguous().view(torch.float16)).all()
    assert not q[0,4:].any()

@pytest.mark.parametrize("n",[31,33])
def test_geometry(n):
    with pytest.raises(ValueError):
        quantize_reference(torch.ones(1,n))


def header_fixture():
    # Four different sums, identical absolute maximum; the half encoding is
    # not the same as truncating the sum to an integer byte.
    x=torch.zeros(2,64,dtype=torch.float32)
    b=x.view(-1,32)
    b[:,:3]=torch.tensor([[127.,0.5,-1.5],[-127.,-0.5,1.5],
                         [127.,-109.5,0.],[-127.,109.5,0.]])
    expected=torch.tensor([126.,-126.,17.5,-17.5],dtype=torch.float16)
    return x,expected

def test_header_bit_patterns():
    import struct
    x,sums=header_fixture()
    q=quantize_reference(x).view(-1,36)
    for block,value in zip(q,sums):
        assert bytes(block[:4].tolist())==struct.pack("<ee",1.,value.item())
