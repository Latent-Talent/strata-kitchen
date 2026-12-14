"""Lossless GGML block storage and eager FP32 reference decoding.

No requantization, custom allocator or persistent runtime GPU allocation.
CUDA fused GEMV is explicitly selected; eager FP32 reference remains available.
Offsets and codebooks follow the pinned ggml source in packed_tables.py.
"""
from dataclasses import dataclass
import json
import struct

import torch

from .packed_tables import IQ4_VALUES, IQ3_GRID

BLOCK_VALUES = 256
BLOCK_BYTES = {"Q4_K": 144, "IQ4_XS": 136, "IQ3_S": 110, "Q4_0": 144}
SCHEMA = "strata-packed-v1"


@dataclass(frozen=True)
class PackedSpec:
    format: str
    rows: int
    cols: int

    def __post_init__(self):
        if self.format not in BLOCK_BYTES:
            raise ValueError("Unsupported packed format")
        if type(self.rows) is not int or type(self.cols) is not int or self.rows < 1 or self.cols < 256 or self.cols % 256:
            raise ValueError("Expected positive rows and columns divisible by 256")

    @property
    def row_bytes(self):
        return self.cols // BLOCK_VALUES * BLOCK_BYTES[self.format]

    def validate(self, raw):
        if (not isinstance(raw, torch.Tensor) or raw.dtype != torch.uint8
                or raw.layout != torch.strided or not raw.is_contiguous()
                or raw.shape != (self.rows, self.row_bytes)
                or raw.device.type not in ("cpu", "cuda")):
            raise ValueError("Expected contiguous uint8 packed rows matching descriptor")


def _half(raw, offset):
    # Explicit contiguous two-byte slices, little-endian host/device ABI.
    return raw[..., offset:offset + 2].contiguous().view(torch.float16).float().squeeze(-1)


def dequantize(raw, spec):
    spec.validate(raw)
    if __import__("sys").byteorder != "little":
        raise RuntimeError("Packed decode requires little-endian host")
    if spec.format == "Q4_0":
        from .checkpoint_rows import decode_rows
        return decode_rows(raw, "Q4_0")
    b = raw.view(spec.rows, spec.cols // 256, BLOCK_BYTES[spec.format])
    d = _half(b, 0)[..., None, None]
    if spec.format == "Q4_K":
        dm = _half(b, 2)[..., None, None]
        s = b[..., 4:16].to(torch.int32)
        sc = torch.cat((s[..., :4] & 63, (s[..., 8:12] & 15) | ((s[..., :4] >> 6) << 4)), -1)
        mn = torch.cat((s[..., 4:8] & 63, (s[..., 8:12] >> 4) | ((s[..., 4:8] >> 6) << 4)), -1)
        q = b[..., 16:].reshape(*b.shape[:-1], 4, 32)
        q = torch.stack((q & 15, q >> 4), dim=-2).reshape(*b.shape[:-1], 8, 32)
        value = d * sc[..., None].float() * q.float() - dm * mn[..., None].float()
    elif spec.format == "IQ4_XS":
        high = b[..., 2].int() | (b[..., 3].int() << 8)
        low = b[..., 4:8].int()
        low = torch.stack((low & 15, low >> 4), dim=-1).flatten(-2)
        shift = torch.arange(8, device=b.device, dtype=torch.int32) * 2
        scales = low | (((high[..., None] >> shift) & 3) << 4)
        q = b[..., 8:].reshape(*b.shape[:-1], 8, 16)
        q = torch.cat((q & 15, q >> 4), dim=-1)
        table = torch.tensor(IQ4_VALUES, dtype=torch.float32, device=b.device)
        value = d * (scales[..., None].float() - 32) * table[q.long()]
    else:
        # 8 groups of 32 values; each contains eight 9-bit grid indices.
        q = b[..., 2:66].reshape(*b.shape[:-1], 8, 8).int()
        shift = torch.arange(8, device=b.device, dtype=torch.int32)
        hi = (b[..., 66:74].int()[..., None] >> shift) & 1
        indices = q | (hi << 8)
        grid = torch.tensor(IQ3_GRID, dtype=torch.int64, device=b.device)
        grid = ((grid[:, None] >> (torch.arange(4, device=b.device) * 8)) & 255).float()
        magnitude = grid[indices.long()].reshape(*b.shape[:-1], 8, 32)
        signs = b[..., 74:106].reshape(*b.shape[:-1], 8, 4).int()
        signs = ((signs[..., None] >> shift) & 1).reshape(*b.shape[:-1], 8, 32)
        s = b[..., 106:110].int()
        s = torch.stack((s & 15, s >> 4), dim=-1).flatten(-2)
        value = d * (1 + 2 * s[..., None]).float() * magnitude * (1 - 2 * signs).float()
    return value.reshape(spec.rows, spec.cols)


def scalar_block(raw, fmt):
    """Independent scalar indexing oracle for one 256-value block."""
    if fmt not in BLOCK_BYTES or len(raw) != BLOCK_BYTES[fmt]:
        raise ValueError("Invalid block")
    d = struct.unpack_from("<e", raw, 0)[0]
    out = []
    for i in range(256):
        g, j = divmod(i, 32)
        if fmt == "Q4_0":
            off=g*18
            scale=struct.unpack_from("<e",raw,off)[0]
            code=(raw[off+2+j%16]>>(4*(j//16)))&15
            out.append(scale*(code-8))
        elif fmt == "Q4_K":
            dm = struct.unpack_from("<e", raw, 2)[0]
            if g < 4:
                scale, minimum = raw[4 + g] % 64, raw[8 + g] % 64
            else:
                scale = raw[8 + g] % 16 + 16 * (raw[g] // 64)
                minimum = raw[8 + g] // 16 + 16 * (raw[g + 4] // 64)
            code = (raw[16 + (g // 2) * 32 + j] >> (4 * (g % 2))) & 15
            out.append(d * scale * code - dm * minimum)
        elif fmt == "IQ4_XS":
            high = int.from_bytes(raw[2:4], "little")
            scale = ((raw[4 + g // 2] >> (4 * (g % 2))) & 15) + 16 * ((high >> (2 * g)) & 3) - 32
            code = (raw[8 + g * 16 + j % 16] >> (4 * (j // 16))) & 15
            out.append(d * scale * IQ4_VALUES[code])
        else:
            index = raw[2 + g * 8 + j // 4] + 256 * ((raw[66 + g] >> (j // 4)) & 1)
            mag = (IQ3_GRID[index] >> (8 * (j % 4))) & 255
            sign = -1 if raw[74 + g * 4 + j // 8] & (1 << (j % 8)) else 1
            scale = (raw[106 + g // 2] >> (4 * (g % 2))) & 15
            out.append(d * (1 + 2 * scale) * mag * sign)
    return out


def synthetic(spec, seed=1):
    """Arbitrary legal code/scale bytes, finite half scale fields; not a quantizer."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randint(0, 256, (spec.rows, spec.row_bytes), dtype=torch.uint8, generator=g)
    b = raw.view(-1, 18 if spec.format == "Q4_0" else BLOCK_BYTES[spec.format])
    # Use exactly representable finite, varied positive half values.
    scales = torch.randint(1, 17, (b.shape[0],), generator=g).half() / 128
    b[:, :2] = scales.contiguous().view(torch.uint8).reshape(-1, 2)
    if spec.format == "Q4_K":
        b[:, 2:4] = (scales / 2).contiguous().view(torch.uint8).reshape(-1, 2)
    return raw


def save_packed(path, raw, spec):
    from safetensors.torch import save_file
    spec.validate(raw)
    if raw.device.type != "cpu":
        raise ValueError("Save requires CPU packed bytes")
    save_file({"packed": raw}, str(path), metadata={"schema": SCHEMA,
              "descriptor": json.dumps({"format": spec.format, "rows": spec.rows, "cols": spec.cols}, sort_keys=True)})


def load_packed(path):
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        if metadata.get("schema") != SCHEMA or list(f.keys()) != ["packed"]:
            raise ValueError("Unexpected packed safetensors schema")
        spec = PackedSpec(**json.loads(metadata["descriptor"]))
        raw = f.get_tensor("packed")
        spec.validate(raw)
        return raw, spec


def packed_gemv_out(raw, spec, x, out, *, backend="strata"):
    """Batched same-bank packed dot products, [T,C] -> [T,R].

    Strict fused CUDA or explicit eager reference; no dense GPU bank on the
    fused path. Caller owns output and stream lifetime. No autograd.
    """
    from .ops import extension_available, _overlaps
    spec.validate(raw)
    if (not isinstance(x, torch.Tensor) or not isinstance(out, torch.Tensor)
            or x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != spec.cols
            or out.shape != (x.shape[0], spec.rows)):
        raise ValueError("Invalid packed GEMV geometry")
    for t in (x, out):
        if (t.device != raw.device or t.dtype != torch.float32 or t.layout != torch.strided
                or not t.is_contiguous() or t.requires_grad or t.is_neg() or t.is_conj()):
            raise ValueError("Expected contiguous FP32 input/output on packed device")
    if _overlaps(out, raw) or _overlaps(out, x):
        raise ValueError("out overlaps input")
    if backend == "native":
        torch.mm(x, dequantize(raw, spec).t(), out=out)
    elif backend == "strata":
        if not raw.is_cuda or not extension_available("packed_gemv_out") or torch.cuda.get_device_capability(raw.device) != (8, 9):
            raise RuntimeError("Packed CUDA extension unavailable; rebuild and restart")
        torch.ops.strata_kitchen.packed_gemv_out(raw, x, out, tuple(BLOCK_BYTES).index(spec.format))
    else:
        raise ValueError("Unknown packed backend")
    return out
