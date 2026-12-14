import json,struct
import torch
from strata_kitchen.comfy.slab_backing import write_slab

def test_slab_safetensors_layout(tmp_path):
    raw=torch.arange(256,dtype=torch.uint8).reshape(1,-1)
    p=tmp_path/"test.safetensors"
    with p.open("wb") as f:write_slab(f,raw)
    with p.open("rb") as f:
        n=struct.unpack("<Q",f.read(8))[0]
        header=json.loads(f.read(n))
        assert header["weight"]=={"dtype":"U8","shape":[1,256],"data_offsets":[0,256]}
        assert f.read()==raw.numpy().tobytes()
