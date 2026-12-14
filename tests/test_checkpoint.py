from types import SimpleNamespace
import numpy as np
import pytest
import torch
from strata_kitchen.checkpoint import spec_for,pack_layer,split_paths
from strata_kitchen.packed import synthetic,PackedSpec
from strata_kitchen.routed import ExpertSpec

def fake(fmt,shape,data,name):
    return SimpleNamespace(tensor_type=SimpleNamespace(name=fmt),shape=shape,data=data,name=name)

def fixture():
    spec=ExpertSpec(3,256,512,"IQ4_XS","Q4_K")
    g=synthetic(PackedSpec("IQ4_XS",3*512,256),3).numpy().reshape(3,512,-1)
    u=synthetic(PackedSpec("IQ4_XS",3*512,256),4).numpy().reshape(3,512,-1)
    d=synthetic(PackedSpec("Q4_K",3*256,512),5).numpy().reshape(3,256,-1)
    p="blk.0."
    ts={p+"ffn_gate_exps.weight":fake("IQ4_XS",(256,512,3),g,"gate"),
        p+"ffn_up_exps.weight":fake("IQ4_XS",(256,512,3),u,"up"),
        p+"ffn_down_exps.weight":fake("Q4_K",(512,256,3),d,"down"),
        p+"ffn_gate_inp.weight":fake("F32",(256,3),np.zeros((3,256),np.float32),"router")}
    return spec,ts,g,u,d

def test_byte_exact_expert_packing():
    spec,ts,g,u,d=fixture()
    actual,bank,router,digest=pack_layer(ts,0)
    assert actual==spec and router.shape==(3,256) and len(digest)==64
    for i in range(3):
        gu,down=spec.matrices(bank,i)
        assert np.array_equal(gu.numpy()[:512],g[i])
        assert np.array_equal(gu.numpy()[512:],u[i])
        assert np.array_equal(down.numpy(),d[i])

def test_reject_mixed_gate_up():
    _,ts,*_=fixture()
    ts["blk.0.ffn_up_exps.weight"].tensor_type.name="Q4_K"
    with pytest.raises(ValueError,match="Unsupported"):
        spec_for(ts,0)

def test_reject_transposed_dimensions():
    _,ts,*_=fixture()
    ts["blk.0.ffn_down_exps.weight"].shape=(256,512,3)
    with pytest.raises(ValueError,match="shape mismatch"):
        spec_for(ts,0)

def test_split_paths(tmp_path):
    a=tmp_path/"m-00001-of-00002.gguf";b=tmp_path/"m-00002-of-00002.gguf"
    a.touch()
    with pytest.raises(FileNotFoundError):split_paths(a)
    b.touch()
    assert split_paths(b)==[a,b]


def test_split_symlink_keeps_logical_name(tmp_path):
    blob=tmp_path/"hash";blob.touch()
    a=tmp_path/"m-00001-of-00002.gguf";b=tmp_path/"m-00002-of-00002.gguf"
    a.symlink_to(blob);b.touch()
    assert split_paths(a)==[a,b]
