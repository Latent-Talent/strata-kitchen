import pytest
import torch

from strata_kitchen.routed import (
    ExpertSpec, make_bank, dense_reference, host_plan, inputs, workspace, check_parity,
)
from strata_kitchen.packed import synthetic


@pytest.mark.parametrize("formats",[("Q4_K","IQ3_S"),("IQ4_XS","Q4_K"),("IQ3_S","IQ4_XS")])
def test_layout_and_reference(formats):
    spec=ExpertSpec(3,256,512,*formats)
    raw=make_bank(spec,90)
    assert raw.shape==(3,spec.stride)
    assert spec.up_offset==spec.intermediate*spec.gu.row_bytes
    assert spec.down_offset==2*spec.up_offset
    for e in range(spec.experts):
        gu,down=spec.matrices(raw,e)
        assert torch.equal(gu,synthetic(spec.gu,90+2*e))
        assert torch.equal(down,synthetic(spec.down,91+2*e))
    x,ids,scores=inputs(spec,2,2)
    out,parts=dense_reference(raw,spec,x,ids,scores)
    torch.testing.assert_close(out,(parts*scores.double()[...,None]).sum(1))
    assert torch.isfinite(out).all()


def test_duplicate_and_permuted_routes():
    spec=ExpertSpec(3,256,256,"IQ3_S","Q4_K")
    raw=make_bank(spec)
    x,ids,scores=inputs(spec,2,2)
    ids[:,1]=ids[:,0]
    y,p=dense_reference(raw,spec,x,ids,scores)
    torch.testing.assert_close(p[:,0],p[:,1])
    z,_=dense_reference(raw,spec,x,ids.flip(1),scores.flip(1))
    torch.testing.assert_close(y,z)


def test_host_plan():
    ids=torch.tensor([[2,1,2],[0,2,1],[-1,7,0]])
    assert host_plan(ids,3)==([0,1,2],[0,2,4,7],[3,8,1,5,0,2,4])


@pytest.mark.parametrize("args",[(0,256,256,"Q4_K","Q4_K"),(257,256,256,"Q4_K","Q4_K"),(3,255,256,"Q4_K","Q4_K"),(3,256,255,"Q4_K","Q4_K"),(3,256,256,"bad","Q4_K")])
def test_invalid_spec(args):
    with pytest.raises(ValueError):
        ExpertSpec(*args)


def test_workspace():
    spec=ExpertSpec(8,2048,512,"IQ3_S","Q4_K")
    plan,mid,parts,out=workspace(spec,4,8,"cpu")
    assert plan.shape==(50,) and plan.dtype==torch.int32
    assert mid.shape==(4,8,512) and parts.shape==(4,8,2048)
    assert out.shape==(4,2048)
    with pytest.raises(ValueError):
        workspace(spec,512,15,"cpu")


def test_parity_rejects_nan_and_large_error():
    with pytest.raises(RuntimeError):
        check_parity(torch.tensor([[float("nan")]]),torch.ones(1,1))
    with pytest.raises(RuntimeError):
        check_parity(torch.zeros(1,2),torch.ones(1,2))
