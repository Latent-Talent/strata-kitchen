import torch
import pytest
from strata_kitchen.routed import ExpertSpec,make_bank,inputs,host_plan,check_parity
from strata_kitchen.q81 import quantize_reference,q81_out,q81_workspace,q81_moe_out,staged_reference
pytestmark=pytest.mark.cuda

def compare_codes(q,x):
    ref=quantize_reference(x.cpu())
    got=q.cpu()
    torch.testing.assert_close(got,ref,rtol=0,atol=0)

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
def test_q81_routed(cuda_extension,gu,dn,t,k,pattern):
    spec=ExpertSpec(8,256,512,gu,dn)
    cpu=make_bank(spec)
    x,i,w=inputs(spec,t,k,pattern=pattern)
    dev=cuda_extension
    raw=cpu.to(dev);a,ids,scores=(v.to(dev) for v in (x,i,w))
    plan,mid,parts,out,xq,hq=q81_workspace(spec,t,k,dev)
    for tile in (1,4):
        q81_moe_out(raw,spec,a,ids,scores,plan,mid,parts,out,xq,hq,tile=tile)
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

def test_real_geometry_and_graph(cuda_extension):
    spec=ExpertSpec(8,2048,512,"IQ3_S","Q4_K")
    dev=cuda_extension
    cpu=make_bank(spec)
    x,i,w=inputs(spec,4,8,pattern="hot")
    raw=cpu.to(dev);a,ids,scores=(v.to(dev) for v in (x,i,w))
    plan,mid,parts,out,xq,hq=q81_workspace(spec,4,8,dev)
    def run():q81_moe_out(raw,spec,a,ids,scores,plan,mid,parts,out,xq,hq)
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

def test_invalid_route(cuda_extension):
    dev=cuda_extension
    spec=ExpertSpec(3,256,256,"Q4_K","IQ3_S")
    raw=make_bank(spec).to(dev)
    x=torch.ones(1,256,device=dev)
    ids=torch.tensor([[0,-1]],device=dev)
    scores=torch.ones(1,2,device=dev)
    plan,mid,parts,out,xq,hq=q81_workspace(spec,1,2,dev)
    q81_moe_out(raw,spec,x,ids,scores,plan,mid,parts,out,xq,hq)
    assert torch.isnan(out).all()
    assert not hq[1].any()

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
