"""IO fuzz tests for malformed, truncated, and corrupted tensor/checkpoint files."""

from __future__ import annotations

import os
import struct
import tempfile
from pathlib import Path

import pytest
import tilefusion as tf
import tilefusion.nn as nn
from tilefusion import _C
from tilefusion.io import (
    GGUF_TYPE,
    GGUFReader,
    GGUFWriter,
    SafetensorsReader,
    load_checkpoint,
    load_safetensors,
    save_checkpoint,
    save_safetensors,
)
from tilefusion.io.checkpoint import load_training_checkpoint


def _write_temp_bytes(tmp_dir: str, name: str, data: bytes) -> str:
    path = os.path.join(tmp_dir, name)
    with open(path, "wb") as f:
        f.write(data)
    return path


def test_load_tensors_fuzz_malformed_and_truncated() -> None:
    """`tf.load_tensors` and `tf.load_tensor_metadata` raise clean exceptions on bad inputs."""
    with tempfile.TemporaryDirectory() as tmp:
        # Missing file
        missing = os.path.join(tmp, "does_not_exist.tf")
        with pytest.raises(Exception):
            _C.load_tensors(missing)
        with pytest.raises(Exception):
            _C.load_tensor_metadata(missing)

        # Empty and garbage files
        for idx, payload in enumerate(
            [
                b"",
                b"\x00" * 16,
                b"NOT_A_VALID_TENSOR_ARCHIVE_HEADER_0123456789",
                bytes(range(256)),
            ]
        ):
            bad_path = _write_temp_bytes(tmp, f"bad_{idx}.tf", payload)
            with pytest.raises(Exception):
                _C.load_tensors(bad_path)
            with pytest.raises(Exception):
                _C.load_tensor_metadata(bad_path)

        # Valid archive truncated at several offsets
        valid_path = os.path.join(tmp, "valid.tf")
        _C.save_tensors(
            valid_path,
            {"w": tf.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=tf.float32, device="cpu")},
            metadata={"step": "1"},
        )
        raw = Path(valid_path).read_bytes()
        assert len(raw) > 16
        for cut in (1, 4, 8, 12, len(raw) // 2, len(raw) - 1):
            trunc_path = _write_temp_bytes(tmp, f"trunc_{cut}.tf", raw[:cut])
            with pytest.raises(Exception):
                _C.load_tensors(trunc_path)


def test_safetensors_fuzz_malformed_and_truncated() -> None:
    """`load_safetensors` and `SafetensorsReader` reject malformed/truncated files cleanly."""
    with tempfile.TemporaryDirectory() as tmp:
        bad_payloads = [
            b"",
            b"\x01\x02\x03",  # < 8-byte header size
            struct.pack("<Q", 0) + b"",  # zero-length JSON header
            struct.pack("<Q", 1024 * 1024 * 1024) + b"{}",  # absurd header size > file size
            struct.pack("<Q", 4) + b"\xff\xfe\xfd\xfc",  # invalid UTF-8
            struct.pack("<Q", 5) + b"{bad!",  # invalid JSON
            struct.pack("<Q", 2) + b"[]",  # JSON array instead of object
            # Out-of-bounds data_offsets
            (
                lambda hdr: struct.pack("<Q", len(hdr)) + hdr
            )(b'{"t":{"dtype":"F32","shape":[2,2],"data_offsets":[0,999999]}}'),
            # Reversed data_offsets
            (
                lambda hdr: struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 16
            )(b'{"t":{"dtype":"F32","shape":[2,2],"data_offsets":[8,4]}}'),
        ]

        for idx, payload in enumerate(bad_payloads):
            p = _write_temp_bytes(tmp, f"bad_{idx}.safetensors", payload)
            with pytest.raises(Exception):
                load_safetensors(p, device="cpu")
            with pytest.raises(Exception):
                with SafetensorsReader(p) as reader:
                    reader.keys()

        # Valid safetensors file truncated at multiple offsets
        valid_st = os.path.join(tmp, "valid.safetensors")
        save_safetensors(
            {"a": tf.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=tf.float32, device="cpu")},
            valid_st,
        )
        raw = Path(valid_st).read_bytes()
        for cut in (4, 8, 16, len(raw) // 2, len(raw) - 1):
            trunc_st = _write_temp_bytes(tmp, f"trunc_{cut}.safetensors", raw[:cut])
            with pytest.raises(Exception):
                load_safetensors(trunc_st, device="cpu")


def test_gguf_fuzz_malformed_and_truncated() -> None:
    """`GGUFReader` raises clean exceptions on malformed, invalid-magic, or truncated GGUF files."""
    with tempfile.TemporaryDirectory() as tmp:
        bad_payloads = [
            b"",
            b"BAD!" + b"\x00" * 32,  # wrong magic
            b"GGUF",  # truncated right after magic
            b"GGUF" + struct.pack("<IQQ", 999, 0, 0),  # unsupported version
            b"GGUF" + struct.pack("<IQQ", 3, 1000000, 1000000),  # huge counts with immediate EOF
            b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 0xFFFFFFFF),  # huge string len
        ]

        for idx, payload in enumerate(bad_payloads):
            p = _write_temp_bytes(tmp, f"bad_{idx}.gguf", payload)
            with pytest.raises(Exception):
                with GGUFReader(p) as r:
                    r.tensor_names()

        # Valid GGUF file truncated at multiple offsets
        valid_gguf = os.path.join(tmp, "valid.gguf")
        writer = GGUFWriter(valid_gguf)
        writer.add_string("general.architecture", "llama")
        writer.add_tensor(
            "blk.0.weight",
            tf.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=tf.float32, device="cpu"),
            ggml_type=GGUF_TYPE.F32,
        )
        writer.write()

        raw = Path(valid_gguf).read_bytes()
        for cut in (3, 8, 16, len(raw) // 2, len(raw) - 1):
            trunc_gguf = _write_temp_bytes(tmp, f"trunc_{cut}.gguf", raw[:cut])
            with pytest.raises(Exception):
                with GGUFReader(trunc_gguf) as r:
                    for name in r.tensor_names():
                        r.read_tensor(name, device="cpu")


def test_checkpoint_loader_fuzz_corrupted_inputs() -> None:
    """`load_checkpoint` and `load_training_checkpoint` fail cleanly on corrupted checkpoints."""
    with tempfile.TemporaryDirectory() as tmp:
        model = nn.Linear(4, 2, bias=True, dtype=tf.float32, device="cpu")

        # Non-existent checkpoint path
        with pytest.raises(Exception):
            load_checkpoint(model, os.path.join(tmp, "missing_ckpt"))
        with pytest.raises(Exception):
            load_training_checkpoint(os.path.join(tmp, "missing_ckpt"))

        # Empty directory
        empty_dir = os.path.join(tmp, "empty_ckpt")
        os.makedirs(empty_dir, exist_ok=True)
        with pytest.raises(Exception):
            load_checkpoint(model, empty_dir)
        with pytest.raises(Exception):
            load_training_checkpoint(empty_dir)

        # Save a valid checkpoint, then corrupt model.safetensors and checkpoint.json
        ckpt_dir = os.path.join(tmp, "valid_ckpt")
        save_checkpoint(ckpt_dir, model=model, extra={"step": 3})

        model_st = Path(ckpt_dir) / "model.safetensors"
        orig_st = model_st.read_bytes()
        model_st.write_bytes(orig_st[:10])
        with pytest.raises(Exception):
            load_checkpoint(model, ckpt_dir, device="cpu")

        # Restore model.safetensors and corrupt checkpoint.json
        model_st.write_bytes(orig_st)
        ckpt_json = Path(ckpt_dir) / "checkpoint.json"
        ckpt_json.write_bytes(b"{corrupted json!!!")
        with pytest.raises(Exception):
            load_training_checkpoint(ckpt_dir, model=model, device="cpu")
