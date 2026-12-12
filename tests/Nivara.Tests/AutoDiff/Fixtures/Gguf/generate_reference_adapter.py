#!/usr/bin/env python3
"""Generate the reference GGUF LoRA adapter fixtures used by
``GgufLoraAdapterReferenceInteropTests``.

The point of these fixtures is independence: the Q4_0/Q8_0 block codecs in
``GgufLoraAdapterIO`` were previously pinned only by a save -> load round-trip, which
cannot tell "correct" from "internally consistent". The bytes here come from
``gguf-py``, the package llama.cpp's conversion scripts use, so a symmetric mistake in
our encoder or decoder shows up as a fixture mismatch.

The adapter has the shape a stock ``convert_lora_to_gguf.py`` run produces:
``general.type=adapter``, ``adapter.type=lora``, ``adapter.lora.alpha``, ggml tensor
names ``blk.N.<target>.weight.lora_[ab]``, and deliberately no
``nivara.base_model_id`` (import must fall back to ``"unknown"``).

Geometry (both ``ne0``/``ne1`` pairs asymmetric so a shape mix-up cannot pass):

    blk.0.attn_q.weight.lora_a   ne=[64, 32]  (rank 32 rows of 64 in-features)
    blk.0.attn_q.weight.lora_b   ne=[32, 96]  (96 out-features rows of rank 32)

Layouts: GGUF stores ``ne=[ne0, ne1]`` with ``ne0`` contiguous; Nivara stores A as
``[in, rank]`` row-major and B as ``[rank, out]`` row-major. The manifest publishes
both the Nivara-layout input (what an artifact holds before ``Save``) and the
Nivara-layout expected values (the reference dequantizer output after the documented
transpose), so the C# tests never have to re-implement the transpose:

    nivara_a[i * rank + r] = gguf_a[r * in + i]
    nivara_b[r * out  + o] = gguf_b[o * rank + r]

Float arrays are stored as base64 of little-endian ``float32`` so exactness survives
serialisation.

Requires ``gguf==0.19.0`` (``pip install gguf``) and a matching numpy; both versions
are recorded in each manifest, so a regeneration that drifts is visible in review.

Usage::

    python generate_reference_adapter.py            # rewrite the committed fixtures
    python generate_reference_adapter.py --check    # regenerate to a temp dir and diff
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFWriter
from gguf.quants import dequantize, quantize

ARCHITECTURE = "qwen2"
ALPHA = 16.0
IN_FEATURES = 64
RANK = 32
OUT_FEATURES = 96
LAYER = 0
TARGET = "q"
BLOCK_ELEMENTS = 32

HERE = Path(__file__).resolve().parent

FIXTURES = (
    ("q4_0-adapter", GGMLQuantizationType.Q4_0),
    ("q8_0-adapter", GGMLQuantizationType.Q8_0),
)


def values(count: int, multiplier: int, modulus: int, bias: int, divisor: float) -> np.ndarray:
    """Deterministic, symmetric-ish value stream (no zeros-only blocks)."""
    return np.array(
        [(((i * multiplier) % modulus) - bias) / divisor for i in range(count)],
        dtype=np.float32,
    )


def b64(array: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype=np.float32).tobytes()).decode("ascii")


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def tensor_entry(
    name: str,
    qtype: GGMLQuantizationType,
    gguf_matrix: np.ndarray,
    nivara_input: np.ndarray,
) -> tuple[bytes, dict]:
    rows = gguf_matrix.shape[0]
    payload = quantize(gguf_matrix, qtype).tobytes()
    expected_length = gguf_matrix.size // BLOCK_ELEMENTS * gguf_quant_size(qtype)
    assert len(payload) == expected_length, (name, len(payload), expected_length)

    reference = dequantize(np.frombuffer(payload, dtype=np.uint8), qtype).astype(np.float32)
    dequantized = reference.reshape(gguf_matrix.shape)
    return payload, {
        "name": name,
        "ggml_type": int(qtype),
        "dtype": qtype.name,
        "ne": [int(gguf_matrix.shape[1]), int(rows)],
        "nivara_input_b64": b64(nivara_input),
        "payload_b64": base64.b64encode(payload).decode("ascii"),
        "payload_sha256": sha256(payload),
        "nivara_expected_b64": b64(np.ascontiguousarray(dequantized.T)),
    }


def gguf_quant_size(qtype: GGMLQuantizationType) -> int:
    from gguf.quants import GGML_QUANT_SIZES

    return GGML_QUANT_SIZES[qtype][1]


def build(stem: str, qtype: GGMLQuantizationType, out_dir: Path) -> tuple[Path, Path]:
    a_input = values(IN_FEATURES * RANK, 37, 61, 30, 7.0).reshape(IN_FEATURES, RANK)
    b_input = values(RANK * OUT_FEATURES, 53, 47, 23, 5.0).reshape(RANK, OUT_FEATURES)

    a_gguf = np.ascontiguousarray(a_input.T)
    b_gguf = np.ascontiguousarray(b_input.T)

    name_a = f"blk.{LAYER}.attn_{TARGET}.weight.lora_a"
    name_b = f"blk.{LAYER}.attn_{TARGET}.weight.lora_b"

    gguf_path = out_dir / f"{stem}.gguf"
    a_payload, a_entry = tensor_entry(name_a, qtype, a_gguf, a_input)
    b_payload, b_entry = tensor_entry(name_b, qtype, b_gguf, b_input)

    writer = GGUFWriter(str(gguf_path), ARCHITECTURE)
    writer.add_type("adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", ALPHA)
    for name, matrix, payload in ((name_a, a_gguf, a_payload), (name_b, b_gguf, b_payload)):
        rows = matrix.shape[0]
        writer.add_tensor(
            name,
            np.frombuffer(payload, dtype=np.uint8),
            raw_shape=[rows, len(payload) // rows],
            raw_dtype=qtype,
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


    manifest = {
        "generator": {
            "package": "gguf",
            "version": importlib.metadata.version("gguf"),
            "numpy": np.__version__,
        },
        "architecture": ARCHITECTURE,
        "alpha": ALPHA,
        "slot": {
            "layer": LAYER,
            "target": TARGET,
            "in_features": IN_FEATURES,
            "rank": RANK,
            "out_features": OUT_FEATURES,
        },
        "file_sha256": sha256(gguf_path.read_bytes()),
        "tensors": [a_entry, b_entry],
    }

    json_path = out_dir / f"{stem}.json"
    # newline="\n" keeps the manifest byte-identical across platforms: the committed blob is LF
    # (see .gitattributes), so a CRLF working-tree copy would make --check fail on Windows.
    with json_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(manifest, indent=2) + "\n")
    return gguf_path, json_path


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="regenerate to a temp dir and diff against the committed fixtures")
    args = parser.parse_args(argv)

    if args.check:
        failures = 0
        with tempfile.TemporaryDirectory() as tmp:
            for stem, qtype in FIXTURES:
                generated = build(stem, qtype, Path(tmp))
                for path in generated:
                    committed = HERE / path.name
                    if not committed.exists() or committed.read_bytes() != path.read_bytes():
                        failures += 1
                        print(f"MISMATCH {committed}")
                    else:
                        print(f"ok       {path.name}")
        return 1 if failures else 0

    for stem, qtype in FIXTURES:
        gguf_path, json_path = build(stem, qtype, HERE)
        print(f"wrote {gguf_path.name} ({gguf_path.stat().st_size} bytes) and {json_path.name} ({json_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
