#!/usr/bin/env python3
"""Exercise the XEIRON reader and CPU decoder with generated Muse models.

Run python tests/test-xeiron.py build/bin/test-xeiron from a writable directory.
"""

import argparse
import base64
import copy
import hashlib
import json
import random
import re
import struct
import subprocess
import tempfile
from pathlib import Path


LANG = "model.language_model."
QUERY = LANG + "layers.0.self_attn.q_proj.weight"
HEAD = "lm_head.weight"
SPLIT = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def config_files():
    vocab = {}
    extra = 256
    for b in range(256):
        if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255:
            vocab[chr(b)] = b
        else:
            vocab[chr(extra)] = b
            extra += 1
    vocab["ab"] = 256
    special = ["<|begin_of_text|>", "<|end_of_text|>", "<|finetune_right_pad|>", "<|eot|>"]
    tokenizer = {
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": SPLIT}, "behavior": "Isolated"},
            {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
        ]},
        "model": {"type": "BPE", "ignore_merges": True, "vocab": vocab, "merges": [["a", "b"]]},
        "added_tokens": [{"id": i, "content": value, "special": True} for i, value in enumerate(special, len(vocab))],
    }
    text = {
        "num_hidden_layers": 2, "hidden_size": 256, "intermediate_size": 512,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128,
        "max_position_embeddings": 512, "sliding_window": 128, "vocab_size": len(vocab) + len(special),
        "layer_types": ["sliding_attention", "full_attention"], "rope_parameters": {"rope_theta": 500000.0},
        "rms_norm_eps": 1e-5, "final_logit_softcapping": 20.0, "output_multiplier": 0.2, "qk_scale_factor": 3.87,
    }
    return {
        "config.json": json.dumps({"model_type": "muse_glimmer", "text_config": text}),
        "tokenizer.json": json.dumps(tokenizer),
        "tokenizer_config.json": json.dumps({"bos_token": special[0], "eos_token": special[1], "pad_token": special[2]}),
    }


def model(alternate=False):
    rng = random.Random(42)
    entries, tables = {}, {}
    payload = bytearray()

    def add(name, data, **info):
        payload.extend(bytes(-len(payload) % 4096))
        entries[name + ".weight"] = dict(info, offset=len(payload), length=len(data))
        payload.extend(data)

    def norm(name, value):
        add(name, struct.pack("<H", value) * 256, shape=[256], quant_fmt="passthrough", dtype="bfloat16", is_passthrough=True)

    def matrix(name, rows, cols, bits, trellis=True):
        blocks = rows * cols // 256
        packed = rng.randbytes(32 * bits * blocks)
        rings = rng.randbytes(4 * blocks)
        centers = b"" if trellis else struct.pack("<e", 0.003) * blocks
        gravity = struct.pack("<e", 0.125) * blocks
        fmt = "clifford_polar_w" + str(bits) + ("a" if bits in (2, 3, 5) else "")
        if trellis:
            width = 8 if bits == 2 else 12
            fmt += f"_enr{width}_sc"
            if str(bits) not in tables:
                points = bytes(rng.randrange(-127, 128) & 255 for _ in range(2 << width))
                tables[str(bits)] = {"L": width, "escala": 1 / 127, "puntos_int8_base64": base64.b64encode(points).decode()}
        add(name, packed + rings + centers + gravity, quant_fmt=fmt + "_sub8", shape=[rows, cols],
            bits=bits, block_size=256, pad_len=0, len_packed=len(packed), len_radii=len(rings),
            len_centers=len(centers), len_gravity=len(gravity), act_scale_offset=None, act_scale_len=0,
            hadamard_group=64 if trellis else 0, is_passthrough=False)

    matrix("lm_head", 261, 256, 4 if alternate else 6, False)
    matrix(LANG + "embed_tokens", 261, 256, 5 if alternate else 6, False)
    norm(LANG + "norm", 0x3f80)
    for i in range(2):
        layer = LANG + f"layers.{i}."
        for part in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            norm(layer + part + "_layernorm", 0x3e00)
        for proj in ("q", "k", "v", "o", "gate"):
            matrix(layer + "self_attn." + proj + "_proj", 128 if proj in ("k", "v") else 256, 256, 4)
        for proj in ("up", "gate", "down"):
            rows, cols = (256, 512) if proj == "down" else (512, 256)
            matrix(layer + "mlp." + proj + "_proj", rows, cols, 2 if alternate else 3)
    norm("visual.norm", 0x3f80)
    norm("dflash.norm", 0x3f80)
    return {
        "formato": {"nombre": "XEIRON", "version": "1.0.0",
                    "required_features": ["anillos", "asimetrico", "clifford_polar", "enrejado", "hadamard", "sin_centro"]},
        "integridad": {"algoritmo": "sha256", "payload_sha256": hashlib.sha256(payload).hexdigest(), "payload_bytes": len(payload)},
        "arch": {"custom": {"config_files": config_files()}}, "entries": entries, "enrejado": tables,
    }, bytes(payload)


def serialize(toc, payload, duplicate=False):
    raw = json.dumps(toc).encode()
    if duplicate:
        raw = raw.replace(b'"lm_head.weight":', b'"lm_head.weight": {}, "lm_head.weight":', 1)
    offset = (256 + len(raw) + 4095) // 4096 * 4096
    header = struct.pack("<8sHHH2xQQ64s160x", b"XEIRON\0\0", 1, 0, 0, len(raw), offset, hashlib.sha256(raw).hexdigest().encode())
    return (header + raw).ljust(offset, b"\0") + payload


def invalid_models(toc, payload):
    good = serialize(toc, payload)
    yield "truncated header", good[:64], "truncated header"
    yield "truncated TOC", good[:280], "truncated TOC"
    yield "truncated payload", good[:-1], "payload size"
    for name, pos, message in [
        ("bad magic", 0, "magic"), ("unsupported major", 8, "version"), ("reserved bits", 14, "reserved"),
        ("misaligned payload", 24, "payload offset"), ("modified SHA", 32, "SHA-256"),
        ("modified TOC", 301, "SHA-256"),
    ]:
        damaged = bytearray(good)
        damaged[pos] ^= 1
        yield name, damaged, message
    yield "duplicate tensor", serialize(toc, payload, duplicate=True), "duplicate key"

    # Recompute the digest for each semantic error, so a failed hash check cannot mask a broken validator.
    for name, path, value, message in [
        ("unknown feature", ("formato", "required_features"), ["unknown_feature"], "unknown_feature"),
        ("out of bounds", ("entries", HEAD, "offset"), 1 << 60, "out-of-range"),
        ("invalid offset type", ("entries", HEAD, "offset"), 0.5, "unsigned integer"),
        ("unaligned offset", ("entries", HEAD, "offset"), 1, "misaligned"),
        ("overflowing length", ("entries", QUERY, "length"), (1 << 64) - 1, "out-of-range"),
        ("overlapping tensors", ("entries", QUERY, "offset"), 0, "overlapping"),
        ("incorrect dimensions", ("entries", QUERY, "shape"), [128, 512], "shape"),
        ("bad section length", ("entries", HEAD, "len_centers"), 0, "sections"),
        ("unsupported format", ("entries", HEAD, "quant_fmt"), "invalid", "unsupported weight format"),
        ("unsupported rotation", ("entries", QUERY, "hadamard_group"), 32, "Hadamard"),
        ("trellis width", ("enrejado", "4", "L"), 8, "trellis parameters"),
        ("trellis scale", ("enrejado", "3", "escala"), 0, "trellis parameters"),
        ("short trellis", ("enrejado", "3", "puntos_int8_base64"), "AAAA", "trellis table length"),
        ("bad base64", ("enrejado", "4", "puntos_int8_base64"), "!" * 10924, "base64"),
    ]:
        broken = copy.deepcopy(toc)
        node = broken
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        yield name, serialize(broken, payload), message


def test(exe, directory, meta_only):
    path = directory / "tiny.xeiron"
    meta = directory / "metadata.bin"

    def run(*cmd, error=None):
        result = subprocess.run([exe, *cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", timeout=60)
        if result.returncode != (1 if error else 0) or (error and not re.search(error, result.stdout, re.I)):
            raise AssertionError(f"{cmd}: expected {error or 'success'}, got exit {result.returncode}\n{result.stdout}")
        return result.stdout

    for alternate in (True, False):
        toc, payload = model(alternate)
        path.write_bytes(serialize(toc, payload))
        output = run("meta", path, meta)
        data = meta.read_bytes()
        if struct.unpack_from("<4sIQ", data) != (b"GGUF", 3, 31):
            raise AssertionError("Expected 27 text weights and 4 synthesized Q/K norms")
        for name in (b"blk.0.attn_q_norm.weight", b"blk.1.attn_k_norm.weight", b"prism.hadamard.weight_names", b"inkling2"):
            if name not in data:
                raise AssertionError(f"Missing metadata: {name}")
        if "skipping 1 visual.* and 1 dflash.*" not in output or b"visual.norm" in data or b"dflash.norm" in data:
            raise AssertionError(f"Incorrect auxiliary tensor filtering\n{output}")
        print(f"PASS metadata ({'P4/P5/T2/T4' if alternate else 'P6/T3/T4'})")
        if not meta_only:
            print(run("run", path).strip().encode("ascii", "backslashreplace").decode())
            print("PASS CPU decode")
    if meta_only:
        print("SKIP CPU decode (--meta-only)")
    for name, damaged, message in invalid_models(toc, payload):
        path.write_bytes(damaged)
        output = run("meta", path, meta, error=message)
        print(f"PASS {name}: {output.strip()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path, help="path to the test-xeiron executable")
    parser.add_argument("--meta-only", action="store_true", help="skip CPU decode and check the reader only")
    parser.add_argument("--work-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.work_dir) as directory:
        test(args.exe.resolve(), Path(directory), args.meta_only)


if __name__ == "__main__":
    main()
