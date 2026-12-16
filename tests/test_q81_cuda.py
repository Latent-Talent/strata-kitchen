import torch
import pytest
from strata_kitchen.routed import ExpertSpec,make_bank,inputs,host_plan,check_parity
from strata_kitchen.q81 import quantize_reference,q81_out,q81_workspace,q81_moe_out,staged_reference
pytestmark=pytest.mark.cuda

def compare_codes(q,x):
    ref=quantize_reference(x.cpu())
    got=q.cpu()
    mismatch=(got!=ref).reshape(-1,36)
    counts=mismatch.sum(0)
    detail={i:int(v) for i,v in enumerate(counts) if v}
    assert not detail, f"Q8_1 byte mismatches by block offset: {detail}; total {int(counts.sum())}"


@pytest.mark.parametrize("kind",["zero","ties","random","clamp"])
def test_quant(cuda_extension,kind):
    if kind=="zero":x=torch.zeros(2,64)
    elif kind=="ties":
        x=torch.zeros(2,64)
        x[:,::32]=127
        x[:,1::32]=0.5
        x[:,2::32]=-1.5
    elif kind=="clamp":x=torch.full((2,64),10000.)
    else:x=torch.randn(7,512,generator=torch.Generator().manual_seed(18))
    dev=cuda_extension
    a=x.to(dev)
    q=torch.empty(x.shape[0],x.shape[1]//32*36,device=dev,dtype=torch.uint8)
    q81_out(a,q)
    compare_codes(q,x)

@pytest.mark.parametrize("gu,dn",[("Q4_K","IQ3_S"),("IQ4_XS","Q4_K"),("IQ3_S","IQ4_XS")])
@pytest.mark.parametrize("t,k,pattern",[(1,3,"spread"),(5,4,"hot"),(7,3,"spread")])
@pytest.mark.parametrize("group32,fused_subwarp",[(False,0),(True,0),(True,8),(True,16)])
def test_q81_routed(cuda_extension,gu,dn,t,k,pattern,group32,fused_subwarp):
    spec=ExpertSpec(8,256,512,gu,dn)
    cpu=make_bank(spec)
    x,i,w=inputs(spec,t,k,pattern=pattern)
    dev=cuda_extension
    raw=cpu.to(dev);a,ids,scores=(v.to(dev) for v in (x,i,w))
    plan,mid,parts,out,xq,hq=q81_workspace(spec,t,k,dev)
    for tile in (1,4):
        q81_moe_out(raw,spec,a,ids,scores,plan,mid,parts,out,xq,hq,tile=tile,group32=group32,fused_subwarp=fused_subwarp)
        compare_codes(xq,x)
        compare_codes(hq,mid.reshape(t*k,spec.intermediate))
        m,p,y=staged_reference(cpu,spec,xq.cpu(),hq.cpu(),i,w)
        check_parity(mid,m)
        check_parity(parts,p)
        check_parity(out,y)
        groups,starts,entries=host_plan(i,spec.experts)
        pp=plan.cpu().tolist()
        assert pp[0]==len(groups)
        assert pp[1:1+len(groups)]==groups
        assert pp[1+spec.experts:1+spec.experts+len(starts)]==starts
        assert pp[2*spec.experts+2:2*spec.experts+2+len(entries)]==entries
    assert torch.equal(raw.cpu(),cpu)

@pytest.mark.parametrize("group32,fused_subwarp",[(False,0),(True,0),(True,8),(True,16)])
def test_real_geometry_and_graph(cuda_extension,group32,fused_subwarp):
    spec=ExpertSpec(8,2048,512,"IQ3_S","Q4_K")
    dev=cuda_extension
    cpu=make_bank(spec)
    x,i,w=inputs(spec,4,8,pattern="hot")
    raw=cpu.to(dev);a,ids,scores=(v.to(dev) for v in (x,i,w))
    plan,mid,parts,out,xq,hq=q81_workspace(spec,4,8,dev)
    def run():q81_moe_out(raw,spec,a,ids,scores,plan,mid,parts,out,xq,hq,group32=group32,fused_subwarp=fused_subwarp)
    stream=torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):run()
    torch.cuda.current_stream(dev).wait_stream(stream)
    torch.cuda.synchronize(dev)
    before=torch.cuda.memory_allocated(dev)
    for _ in range(20):run()
    torch.cuda.synchronize(dev)
    assert torch.cuda.memory_allocated(dev)==before
    graph=torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph,stream=stream):run()
        for seed in (51,72):
            xx,ii,ww=inputs(spec,4,8,seed)
            a.copy_(xx);ids.copy_(ii);scores.copy_(ww)
            graph.replay()
            m,p,y=staged_reference(cpu,spec,xq.cpu(),hq.cpu(),ii,ww)
            check_parity(mid,m);check_parity(parts,p);check_parity(out,y)
    finally:
        torch.cuda.synchronize(dev)
        graph.reset()

@pytest.mark.parametrize("group32,fused_subwarp",[(False,0),(True,0),(True,8),(True,16)])
def test_invalid_route(cuda_extension,group32,fused_subwarp):
    dev=cuda_extension
    spec=ExpertSpec(3,256,256,"Q4_K","IQ3_S")
    raw=make_bank(spec).to(dev)
    x=torch.ones(1,256,device=dev)
    ids=torch.tensor([[0,-1]],device=dev)
    scores=torch.ones(1,2,device=dev)
    plan,mid,parts,out,xq,hq=q81_workspace(spec,1,2,dev)
    q81_moe_out(raw,spec,x,ids,scores,plan,mid,parts,out,xq,hq,group32=group32,fused_subwarp=fused_subwarp)
    assert torch.isnan(out).all()
    assert not hq[1].any()
    # Reuse poisoned scratch and switch the invalid route to the other slot.
    hq.fill_(0xA5)
    ids.copy_(torch.tensor([[-1,0]],device=dev))
    q81_moe_out(raw,spec,x,ids,scores,plan,mid,parts,out,xq,hq,group32=group32,fused_subwarp=fused_subwarp)
    assert torch.isnan(out).all()
    assert not hq[0].any()

def test_contract(cuda_extension):
    dev=cuda_extension
    spec=ExpertSpec(3,256,256,"Q4_K","IQ3_S")
    raw=make_bank(spec).to(dev)
    x,i,w=(v.to(dev) for v in inputs(spec,2,2))
    plan,mid,parts,out,xq,hq=q81_workspace(spec,2,2,dev)
    op=torch.ops.strata_kitchen.packed_q81_moe_out
    with pytest.raises(RuntimeError,match="scratch geometry"):
        op(raw,x,i,w,plan,mid,parts,out,xq[:,:-1].contiguous(),hq,0,2,1)
    with pytest.raises(RuntimeError,match="overlaps"):
        op(raw,x,i,w,plan,mid,parts,x,xq,hq,0,2,1)
    with pytest.raises(RuntimeError,match="Fused quantization"):
        op(raw,x,i,w,plan,mid,parts,out,xq,hq,0,2,1,False,8)
    with pytest.raises(RuntimeError,match="Fused quantization"):
        op(raw,x,i,w,plan,mid,parts,out,xq,hq,0,2,1,True,32)


def header_fixture():
    # Four different sums, identical absolute maximum; the half encoding is
    # not the same as truncating the sum to an integer byte.
    x=torch.zeros(2,64,dtype=torch.float32)
    b=x.view(-1,32)
    b[:,:3]=torch.tensor([[127.,0.5,-1.5],[-127.,-0.5,1.5],
                         [127.,-109.5,0.],[-127.,109.5,0.]])
    expected=torch.tensor([126.,-126.,17.5,-17.5],dtype=torch.float16)
    return x,expected

def test_half2_header_exact(cuda_extension):
    import struct
    x,sums=header_fixture()
    dev=cuda_extension
    q=torch.full((2,72),0xA5,device=dev,dtype=torch.uint8)
    q81_out(x.to(dev),q)
    for block,value in zip(q.cpu().view(-1,36),sums):
        assert bytes(block[:4].tolist())==struct.pack("<ee",1.,value.item())
    compare_codes(q,x)

def test_header_alignment(cuda_extension):
    x=torch.zeros(1,32,device=cuda_extension)
    raw=torch.full((37,),0xA5,device=cuda_extension,dtype=torch.uint8)
    q=raw[1:].view(1,36)
    with pytest.raises(RuntimeError,match="header alignment"):
        q81_out(x,q)
    assert (raw==0xA5).all()


@pytest.mark.parametrize("fused_subwarp",[0,8,16])
def test_group32_large_route_plan(cuda_extension,fused_subwarp):
    spec=ExpertSpec(256,256,256,"IQ3_S","IQ4_XS")
    cpu=make_bank(spec)
    dev=cuda_extension
    x,ids,scores=inputs(spec,64,8)
    raw=cpu.to(dev);a,i,w=(v.to(dev) for v in (x,ids,scores))
    plan,mid,parts,out,xq,hq=q81_workspace(spec,64,8,dev)
    q81_moe_out(raw,spec,a,i,w,plan,mid,parts,out,xq,hq,group32=True,fused_subwarp=fused_subwarp)
    groups,starts,entries=host_plan(ids,spec.experts)
    pp=plan.cpu().tolist()
    assert pp[0]==len(groups)
    assert pp[1:1+len(groups)]==groups
    assert pp[257:257+len(starts)]==starts
    assert pp[514:514+len(entries)]==entries
    compare_codes(xq,x)
    compare_codes(hq,mid.reshape(-1,256))
    for t in (0,31,63):
        m,p,y=staged_reference(cpu,spec,xq[t:t+1].cpu(),hq[t*8:(t+1)*8].cpu(),ids[t:t+1],scores[t:t+1])
        check_parity(mid[t:t+1],m);check_parity(parts[t:t+1],p);check_parity(out[t:t+1],y)


@pytest.mark.parametrize("fmt",["IQ4_XS","Q4_0"])
@pytest.mark.parametrize("t",[1,3,5,9,17])
@pytest.mark.parametrize("pattern",["hot","spread"])
def test_native_fused_gu_exact(cuda_extension,fmt,t,pattern):
    # Compare the new fused route directly with the qualified unfused
    # INT8 path, including all activation bytes and final output.
    spec=ExpertSpec(8,2048,512,fmt,fmt)
    dev=cuda_extension
    raw=make_bank(spec).to(dev)
    x,ids,scores=(v.to(dev) for v in inputs(spec,t,4,pattern=pattern))
    old=q81_workspace(spec,t,4,dev)
    new=q81_workspace(spec,t,4,dev)
    q81_moe_out(raw,spec,x,ids,scores,*old,group32=True,fused_subwarp=128)
    q81_moe_out(raw,spec,x,ids,scores,*new,group32=True,fused_subwarp=256)
    # Only active plan entries are initialized. Compare numerical outputs.
    for a,b in zip(old[1:],new[1:]):
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    stream=torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    graph=torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph,stream=stream):
            q81_moe_out(raw,spec,x,ids,scores,*new,group32=True,fused_subwarp=256)
        xx,ii,ww=inputs(spec,t,4,seed=74,pattern=pattern)
        x.copy_(xx);ids.copy_(ii);scores.copy_(ww)
        q81_moe_out(raw,spec,x,ids,scores,*old,group32=True,fused_subwarp=128)
        graph.replay()
        for a,b in zip(old[1:],new[1:]):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
    finally:
        torch.cuda.synchronize(dev)
        graph.reset()
