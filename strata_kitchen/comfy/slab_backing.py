"""Bounded file-backed layer staging for ComfyUI native AIMDO.

Use the same safetensors mapping and TensorFileSlice contract as the native
loader. Scratch files are private, not checkpoint modifications. On Linux
unlink after successful mapping; open mapping/descriptor owns the lifetime.
No global cache drop, manual GPU allocation, or custom native pinning.
"""
import json
import logging
import mmap
import os
from pathlib import Path
import shutil
import struct
import tempfile

import torch

log=logging.getLogger(__name__)
MIB=1024**2

def advise_cold(fd,offset=0,length=0):
    if hasattr(os,"posix_fadvise") and hasattr(os,"POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd,offset,length,os.POSIX_FADV_DONTNEED)
            return True
        except OSError:
            pass
    return False

def cool_sources(ckpt):
    """Discard only checkpoint read mappings/cache where the OS permits."""
    for reader in ckpt.readers:
        m=getattr(getattr(reader,"data",None),"_mmap",None)
        if m is not None and hasattr(m,"madvise") and hasattr(mmap,"MADV_DONTNEED"):
            try:m.madvise(mmap.MADV_DONTNEED)
            except (OSError,ValueError):pass
    for path in ckpt.paths:
        with open(path,"rb") as f:advise_cold(f.fileno())

def write_slab(f,raw):
    if raw.device.type!="cpu" or raw.dtype!=torch.uint8 or not raw.is_contiguous() or raw.ndim!=2:
        raise ValueError("Expected contiguous CPU byte slab")
    n=raw.numel()
    header=json.dumps({"weight":{"dtype":"U8","shape":list(raw.shape),"data_offsets":[0,n]}},separators=(",",":")).encode()
    header+=b" "*((-len(header))%8)
    f.write(struct.pack("<Q",len(header)));f.write(header)
    view=memoryview(raw.numpy()).cast("B")
    try:
        for lo in range(0,n,32*MIB):
            chunk=view[lo:lo+32*MIB]
            if f.write(chunk)!=len(chunk):raise OSError("Short packed slab write")
    finally:view.release()
    f.flush()
    os.fsync(f.fileno())
    advise_cold(f.fileno())

class SlabBacking:
    """Temporary scratch capacity bounded by total packed weight size."""
    def __init__(self,directory,required_bytes):
        if os.name!="posix":raise RuntimeError("File-backed model benchmark currently requires Linux/WSL")
        directory=Path(directory).resolve()
        directory.mkdir(parents=True,exist_ok=True)
        free=shutil.disk_usage(directory).free
        if free<required_bytes+2*1024**3:raise RuntimeError(f"Need {required_bytes/1024**3:.2f} GiB scratch plus 2 GiB headroom at {directory}; available {free/1024**3:.2f} GiB")
        self.directory=directory
        self.disk_free=free
        self.bytes=0
    def map(self,raw):
        import comfy.utils
        fd,path=tempfile.mkstemp(prefix="strata-slab-",suffix=".safetensors",dir=self.directory)
        try:
            with os.fdopen(fd,"wb") as f:write_slab(f,raw)
            state,_=comfy.utils.load_safetensors(path)
            weight=state["weight"]
            storage=weight.untyped_storage()
            info=getattr(storage,"_comfy_tensor_file_slice",None)
            if info is None or info.size!=raw.numel() or weight.shape!=raw.shape or weight.dtype!=torch.uint8:
                raise RuntimeError("Native safetensors mapping did not expose exact TensorFileSlice")
            # Validate byte samples without faulting the full mapped file.
            a=weight.view(-1);b=raw.view(-1)
            for lo in (0,max(0,raw.numel()//2-32),max(0,raw.numel()-64)):
                if not torch.equal(a[lo:lo+64],b[lo:lo+64]):raise RuntimeError("Mapped slab byte mismatch")
            self.bytes+=raw.numel()
            return weight
        finally:
            # POSIX mapped file and native file descriptor survive unlink.
            # No named scratch remains after successful or failed staging.
            os.unlink(path)
