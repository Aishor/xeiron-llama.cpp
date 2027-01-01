#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
# Commercial license: xeiron.forge@gmail.com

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


def model(alternate=False, vision=False):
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
    files = config_files()
    if vision:
        config = json.loads(files["config.json"])
        config["vision_config"] = dict(model_type="muse_glimmer_vision", use_ij_pos_encoding=True,
            hidden_size=256, intermediate_size=256, num_attention_heads=2, num_hidden_layers=1,
            layer_norm_eps=1e-5, hidden_act="gelu", patch_temporal=2, video_compression_ratio=4,
            patch_size=14, merge_size=2, pos_emb_height=32, pos_emb_width=32,
            rope_parameters={"rope_theta": 10000}, layer_types=["full_attention"])
        files["config.json"] = json.dumps(config)
        files["processor_config.json"] = json.dumps({"image_processor": dict(patch_size=14, merge_size=2,
            temporal_patch_size=2, image_mean=[0.5]*3, image_std=[0.5]*3)})

        def bf16(i):
            return struct.pack("<f", float(i))[2:]

        def plain(name, shape, raw):
            add(name, raw, shape=shape, dtype="bfloat16", quant_fmt="passthrough", is_passthrough=True)
            entries[name] = entries.pop(name + ".weight")

        def t4c(name, rows, cols):
            blocks = rows*cols//256
            centers = b"".join(struct.pack("<e", i)*(cols//256) for i in range(rows))
            add(name, bytes(132*blocks) + centers + bytes(2*blocks), quant_fmt="clifford_polar_w4_enr12_sub8",
                shape=[rows, cols], bits=4, block_size=256, pad_len=0, len_packed=128*blocks,
                len_radii=4*blocks, len_centers=2*blocks, len_gravity=2*blocks,
                act_scale_offset=None, act_scale_len=0, hadamard_group=64, is_passthrough=False)

        plain("visual.patch_embedder.patch_embedding.weight", [256, 1176],
              b"".join(bf16(i)*588 for i in range(512)))
        plain("visual.patch_embedder.position_embedding_table.weight", [1024, 256], bytes(1024*256*2))
        prefix = "visual.layers.0."
        for norm_name in ("visual.ln_pre", "visual.ln_post", prefix+"norm1", prefix+"norm2"):
            norm(norm_name, 0x3f80)
            plain(norm_name+".bias", [256], bytes(512))
        for proj in ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj", "mlp.fc1", "mlp.fc2"):
            t4c(prefix+proj, 256, 256)
            plain(prefix+proj+".bias", [256], b"".join(bf16(i) for i in range(256)))
        t4c("visual.adapter.fc1", 4096, 1024)
        t4c("visual.adapter.fc2", 4096, 4096)
        t4c("visual.head.projection", 256, 4096)
    else:
        norm("visual.norm", 0x3f80)
    norm("dflash.norm", 0x3f80)
    return {
        "formato": {"nombre": "XEIRON", "version": "1.0.0",
                    "required_features": ["anillos", "asimetrico", "clifford_polar", "enrejado", "hadamard", "sin_centro"]},
        "integridad": {"algoritmo": "sha256", "payload_sha256": hashlib.sha256(payload).hexdigest(), "payload_bytes": len(payload)},
        "arch": {"custom": {"config_files": files}}, "entries": entries, "enrejado": tables,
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

    vision_path = str(path) + "#vision"
    path.write_bytes(serialize(toc, payload))
    run("meta", vision_path, meta, error="missing vision_config")
    toc, payload = model(vision=True)
    path.write_bytes(serialize(toc, payload))
    run("meta", vision_path, meta)
    data = meta.read_bytes()
    if struct.unpack_from("<4sIQ", data) != (b"GGUF", 3, 26) or b"muse-glimmer-1.5" not in data:
        raise AssertionError("incorrect vision metadata")

    def dump(name, first, count):
        run("dump", vision_path, name, str(first), str(count), meta)
        raw = meta.read_bytes()
        return struct.unpack(f"<{len(raw)//4}f", raw)

    for part in ("q", "k", "v"):
        values = dump("v.blk.0.attn_" + part + ".bias", 0, 1)
        order = [i//128*128 + (i % 128)//2 + (i % 2)*64 for i in range(256)]
        if values != tuple(order if part != "v" else range(256)):
            raise AssertionError("incorrect RoPE bias " + part)
        values = dump("v.blk.0.attn_" + part + ".weight", 127, 3)
        rows = [127, 128, 192] if part != "v" else [127, 128, 129]
        if values != tuple(row for row in rows for _ in range(256)):
            raise AssertionError("incorrect T4C row order " + part)
    for slab in range(2):
        values = dump("v.patch_embd.weight" + (".1" if slab else ""), 41, 2)
        if values != (float(slab),)*14 + (float(2 + slab),)*14:
            raise AssertionError("incorrect temporal patch split")
    print("PASS vision metadata, T4C, Q/K weights and biases, V and temporal slabs")

    for name, key, value, message in [
        ("missing", None, None, "missing vision tensor"),
        ("extra", None, None, "unread vision tensor"),
        ("bad bias", "shape", [128, 2], "invalid BF16"),
        ("bad patch", "dtype", "float16", "invalid BF16"),
        ("bad matrix", "shape", [128, 512], "shape or sections"),
        ("bad centers", "len_centers", 0, "shape or sections"),
        ("bad rotation", "hadamard_group", 0, "Hadamard"),
    ]:
        broken = copy.deepcopy(toc)
        entries = broken["entries"]
        q = "visual.layers.0.attn.q_proj."
        if name == "missing":
            entries["other.weight"] = entries.pop(q + "weight")
        elif name == "extra":
            entries["visual.unknown"] = entries.pop(HEAD)
        elif name == "bad patch":
            entries["visual.patch_embedder.patch_embedding.weight"][key] = value
        else:
            entries[q + ("bias" if name == "bad bias" else "weight")][key] = value
        path.write_bytes(serialize(broken, payload))
        run("meta", vision_path, meta, error=message)
        print("PASS vision " + name)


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
