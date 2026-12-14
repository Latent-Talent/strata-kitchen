import struct

import pytest
import torch

from strata_kitchen.packed import (BLOCK_BYTES, PackedSpec, dequantize, scalar_block,
                                   synthetic, save_packed, load_packed)


@pytest.mark.parametrize("fmt", BLOCK_BYTES)
@pytest.mark.parametrize("shape", [(1, 256), (3, 512), (2, 2048)])
def test_scalar_parity(fmt, shape):
    spec = PackedSpec(fmt, *shape)
    raw = synthetic(spec, 17)
    expected = torch.tensor([scalar_block(bytes(b.tolist()), fmt)
                             for b in raw.view(-1, BLOCK_BYTES[fmt])]).reshape(shape)
    torch.testing.assert_close(dequantize(raw, spec), expected, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", BLOCK_BYTES)
def test_safetensors_byte_roundtrip(fmt, tmp_path):
    pytest.importorskip("safetensors")
    spec = PackedSpec(fmt, 3, 512)
    raw = synthetic(spec, 19)
    path = tmp_path / "weights.safetensors"
    save_packed(path, raw, spec)
    actual, descriptor = load_packed(path)
    assert descriptor == spec
    assert torch.equal(raw, actual)


@pytest.mark.parametrize("fmt", BLOCK_BYTES)
def test_invalid_storage(fmt):
    spec = PackedSpec(fmt, 2, 256)
    raw = synthetic(spec)
    with pytest.raises(ValueError):
        dequantize(raw.float(), spec)
    with pytest.raises(ValueError):
        dequantize(raw[:, :-1], spec)
    with pytest.raises(ValueError):
        PackedSpec(fmt, 2, 255)


def test_known_q4():
    block = bytearray(144)
    struct.pack_into("<ee", block, 0, 0.5, 0.25)
    block[4:8] = bytes([1, 2, 3, 4])
    block[8:12] = bytes([4, 3, 2, 1])
    block[16:] = bytes([0xA3] * 128)
    result = dequantize(torch.tensor(list(block), dtype=torch.uint8).view(1, -1),
                        PackedSpec("Q4_K", 1, 256))
    assert result[0, 0].item() == 0.5
    assert result[0, 32].item() == 9.25
    assert result[0, 128].item() == 0


def test_known_iq4():
    block = bytearray(136)
    struct.pack_into("<eH", block, 0, 0.5, 0xAAAA)
    block[4:8] = bytes([0x11] * 4)
    block[8:] = bytes([0x80] * 128)
    result = dequantize(torch.tensor(list(block), dtype=torch.uint8).view(1, -1),
                        PackedSpec("IQ4_XS", 1, 256))
    assert result[0, 0].item() == -63.5
    assert result[0, 16].item() == 0.5


def test_known_iq3():
    block = bytearray(110)
    struct.pack_into("<e", block, 0, 0.5)
    block[2] = 1
    block[74] = 1
    result = dequantize(torch.tensor(list(block), dtype=torch.uint8).view(1, -1),
                        PackedSpec("IQ3_S", 1, 256))
    assert result[0, :8].tolist() == [-1.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
