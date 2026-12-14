import pytest
import torch
from strata_kitchen.routed import (
    ExpertSpec,make_bank,inputs,workspace,grouped_out,host_plan,dense_reference,check_parity,
)

pytestmark=pytest.mark.cuda


def assert_plan(plan,ids,experts):
    groups,starts,entries=host_plan(ids,experts)
    p=plan.cpu().tolist()
    assert p[0]==len(groups)
    assert p[1:1+len(groups)]==groups
    assert p[1+experts:1+experts+len(starts)]==starts
    assert p[2*experts+2:2*experts+2+len(entries)]==entries


@pytest.mark.parametrize("gu,down",[("Q4_K","IQ3_S"),("IQ4_XS","Q4_K"),("IQ3_S","IQ4_XS")])
@pytest.mark.parametrize("t,k,pattern",[(1,4,"spread"),(5,4,"hot"),(7,3,"spread")])
def test_grouped_parity(cuda_extension,gu,down,t,k,pattern):
    spec=ExpertSpec(8,256,512,gu,down)
    cpu=make_bank(spec,81)
    x,ids,scores=inputs(spec,t,k,pattern=pattern)
    ref,refparts=dense_reference(cpu,spec,x,ids,scores)
    dev=cuda_extension
    raw=cpu.to(dev)
    a,i,w=(v.to(dev) for v in (x,ids,scores))
    plan,mid,parts,out=workspace(spec,t,k,dev)
    for tile in (1,4):
        assert grouped_out(raw,spec,a,i,w,plan,mid,parts,out,tile=tile) is out
        check_parity(out,ref)
        check_parity(parts,refparts)
        assert_plan(plan,ids,spec.experts)
    assert torch.equal(raw.cpu(),cpu)


def test_real_geometry_and_reuse(cuda_extension):
    spec=ExpertSpec(8,2048,512,"IQ3_S","Q4_K")
    cpu=make_bank(spec)
    x,ids,scores=inputs(spec,4,8,pattern="hot")
    ref,refparts=dense_reference(cpu,spec,x,ids,scores)
    dev=cuda_extension
    raw=cpu.to(dev)
    a,i,w=(v.to(dev) for v in (x,ids,scores))
    plan,mid,parts,out=workspace(spec,4,8,dev)
    grouped_out(raw,spec,a,i,w,plan,mid,parts,out)
    check_parity(out,ref)
    check_parity(parts,refparts)
    torch.cuda.synchronize(dev)
    before=torch.cuda.memory_allocated(dev)
    for _ in range(20):
        grouped_out(raw,spec,a,i,w,plan,mid,parts,out)
    torch.cuda.synchronize(dev)
    assert torch.cuda.memory_allocated(dev)==before


def test_invalid_and_duplicate_ids(cuda_extension):
    spec=ExpertSpec(3,256,256,"Q4_K","IQ4_XS")
    dev=cuda_extension
    cpu=make_bank(spec)
    x=torch.randn(3,256)*0.02
    ids=torch.tensor([[1,1],[0,-1],[3,2]])
    scores=torch.full((3,2),0.5)
    ref,_=dense_reference(cpu,spec,x[:1],ids[:1],scores[:1])
    raw=cpu.to(dev)
    a,i,w=(v.to(dev) for v in (x,ids,scores))
    plan,mid,parts,out=workspace(spec,3,2,dev)
    grouped_out(raw,spec,a,i,w,plan,mid,parts,out)
    assert_plan(plan,ids,3)
    check_parity(out[:1],ref)
    assert torch.isnan(out[1:]).all()


def test_graph_rebuilds_plan(cuda_extension):
    spec=ExpertSpec(8,256,256,"IQ3_S","IQ4_XS")
    cpu=make_bank(spec)
    dev=cuda_extension
    x,ids,scores=inputs(spec,4,3,pattern="hot")
    raw=cpu.to(dev)
    a,i,w=(v.to(dev) for v in (x,ids,scores))
    plan,mid,parts,out=workspace(spec,4,3,dev)
    def run():
        grouped_out(raw,spec,a,i,w,plan,mid,parts,out)
    stream=torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream(dev).wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph,stream=stream):
            run()
        for seed in (51,72):
            xx,ii,ww=inputs(spec,4,3,seed)
            a.copy_(xx);i.copy_(ii);w.copy_(ww)
            graph.replay()
            ref,p=dense_reference(cpu,spec,xx,ii,ww)
            check_parity(out,ref)
            check_parity(parts,p)
            assert_plan(plan,ii,spec.experts)
    finally:
        torch.cuda.synchronize(dev)
        graph.reset()


def test_direct_contract(cuda_extension):
    spec=ExpertSpec(3,256,256,"Q4_K","Q4_K")
    dev=cuda_extension
    x,ids,scores=inputs(spec,2,2)
    raw=make_bank(spec).to(dev)
    a,i,w=(v.to(dev) for v in (x,ids,scores))
    plan,mid,parts,out=workspace(spec,2,2,dev)
    op=torch.ops.strata_kitchen.packed_grouped_moe_out
    with pytest.raises(RuntimeError,match="geometry"):
        op(raw,a,i,w,plan[:-1],mid,parts,out,0,0,4)
    with pytest.raises(RuntimeError,match="tile"):
        op(raw,a,i,w,plan,mid,parts,out,0,0,2)
    with pytest.raises(RuntimeError,match="overlaps"):
        op(raw,a,i,w,plan,mid,parts,a,0,0,4)
