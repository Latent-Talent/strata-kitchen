import torch
from strata_kitchen.comfy.qwen4_model import rms,causal_conv,text_rope,align,causal_mask

def test_causal_conv_chunk():
    x=torch.arange(30,dtype=torch.float32).view(10,3)
    w=torch.arange(12,dtype=torch.float32).view(3,4)
    y,h=causal_conv(x,w,None,3)
    a,ha=causal_conv(x[:2],w,None,3)
    b,hb=causal_conv(x[2:],w,ha,3)
    torch.testing.assert_close(torch.cat((a,b)),y,rtol=0,atol=0)
    torch.testing.assert_close(hb,h,rtol=0,atol=0)

def test_text_rope_zero_and_norm():
    x=torch.randn(3,2,16)
    y=text_rope(x,torch.arange(3),8,10000.)
    torch.testing.assert_close(x[0],y[0])
    torch.testing.assert_close(x.norm(dim=-1),y.norm(dim=-1))
    assert torch.equal(x[...,8:],y[...,8:])

def test_rms_and_alignment():
    x=torch.tensor([[3.,4.]])
    torch.testing.assert_close(rms(x,torch.ones(2),0.),x/(12.5**.5))
    assert align(257)==512 and align(256)==256

def test_causal_mask_absolute_draft_offset():
    expected=torch.ones(3,3,dtype=torch.bool).tril()
    assert torch.equal(causal_mask(torch.arange(1,4),3),expected)
    assert torch.equal(causal_mask(torch.arange(4,6),5),torch.tensor([[True,True,True,True,False],[True,True,True,True,True]]))
