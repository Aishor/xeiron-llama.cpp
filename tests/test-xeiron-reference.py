#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Axel Rocholl Gullón
#
# Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
# Commercial license: xeiron.forge@gmail.com

"""Compare test-xeiron CPU rows to the XEIRON specification and optional Muse BF16 weights.

Usage: python tests/test-xeiron-reference.py build/bin/test-xeiron A3-L.xeiron [more.xeiron ...] --original HF_DIR
The first model supplies the layer 10 and SQNR tests. Additional models extend format coverage.
"""

import argparse
import base64
import json
import math
import struct
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np


LANG = "model.language_model."
LAYER = LANG + "layers.10."
DOWN = LAYER + "mlp.down_proj.weight"
QUERY = LAYER + "self_attn.q_proj.weight"
KEY = LAYER + "self_attn.k_proj.weight"
HEAD = "lm_head.weight"
EMBED = LANG + "embed_tokens.weight"
MATRICES = {
    DOWN: "blk.10.ffn_down.weight",
    QUERY: "blk.10.attn_q.weight",
    KEY: "blk.10.attn_k.weight",
    HEAD: "output.weight",
    EMBED: "token_embd.weight",
}
NORMS = {
    LAYER + "input_layernorm.weight": "blk.10.attn_norm.weight",
    LAYER + "post_attention_layernorm.weight": "blk.10.post_attention_norm.weight",
    LAYER + "pre_feedforward_layernorm.weight": "blk.10.ffn_norm.weight",
    LAYER + "post_feedforward_layernorm.weight": "blk.10.post_ffw_norm.weight",
    LANG + "norm.weight": "output_norm.weight",
}


def read_toc(path):
    with path.open("rb") as f:
        header = f.read(256)
        if header[:8] != b"XEIRON\0\0":
            raise ValueError(f"{path}: invalid magic")
        length, payload = struct.unpack_from("<QQ", header, 16)
        toc = json.loads(f.read(length))
    config = json.loads(toc["arch"]["custom"]["config_files"]["config.json"])["text_config"]
    return payload, toc["entries"], toc["enrejado"], config


def bf16(raw):
    return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")


def decode(packed, rings, centers, gravity, entry, tables):
    # Each plane reads the last L bits, including the current code. Pad each block separately.
    b = entry["bits"]
    trellis = "_enr" in entry["quant_fmt"]
    width = tables[str(b)]["L"] if trellis else 2 * b
    bits = np.unpackbits(packed.reshape(-1, 32 * b), axis=1, bitorder="big")
    padded = np.pad(bits, ((0, 0), (width - 2 * b, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, width, axis=1)[:, ::2 * b]
    codes = windows @ (1 << np.arange(width - 1, -1, -1, dtype=np.uint16))
    if trellis:
        table = tables[str(b)]
        raw = base64.b64decode(table["puntos_int8_base64"], validate=True)
        points = np.frombuffer(raw, np.int8).reshape(1 << width, 2)[codes] * np.float32(table["escala"])
    else:
        # Polar W4, W5a and W6 all use b-1 radius bits and b+1 angle bits.
        n_r, n_theta = 1 << (b - 1), 1 << (b + 1)
        theta = np.float32(-np.pi + np.pi / n_theta) + (codes // n_r).astype(np.float32) * np.float32(2 * np.pi / n_theta)
        radius = (codes % n_r + 0.5) / n_r
        angle = theta.astype(np.float64)
        points = (radius[..., None] * np.stack((np.cos(angle), np.sin(angle)), axis=-1)).astype(np.float32)

    nibbles = np.stack((rings & 15, rings >> 4), axis=-1).reshape(-1, 8)
    scales = gravity[:, None] * ((nibbles.astype(np.float32) + 1) / 16)
    weights = points.reshape(-1, 8, 32) * scales[:, :, None]
    if centers.size:
        weights += centers[:, None, None]
    return weights.reshape(-1, entry["shape"][1])


def reference_rows(path, payload, entry, tables, rows):
    width = entry["shape"][1]
    n_blocks = width // 256
    sections = []
    with path.open("rb") as f:
        offset = payload + entry["offset"]
        for key, dtype in (("len_packed", "u1"), ("len_radii", "u1"), ("len_centers", "<f2"), ("len_gravity", "<f2")):
            stride = entry[key] // entry["shape"][0]
            chunks = []
            for row in rows:
                f.seek(offset + int(row) * stride)
                chunks.append(f.read(stride))
            offset += entry[key]
            section = np.frombuffer(b"".join(chunks), dtype)
            sections.append(section if dtype == "u1" else section.astype(np.float32))
    if sections[3].size != len(rows) * n_blocks:
        raise ValueError("unexpected gravity count")
    return decode(*sections, entry, tables)


@contextmanager
def dump(exe, path, name, starts, count):
    cmd = [str(exe), "dump", str(path), name, ",".join(map(str, starts)), str(count), "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            yield proc.stdout
            if proc.stdout.read(1):
                raise ValueError(f"{name}: extra data from dump")
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, cmd)
        finally:
            if proc.poll() is None:
                proc.kill()


def read_rows(stream, count, width):
    raw = stream.read(count * width * 4)
    return np.frombuffer(raw, dtype="<f4").reshape(count, width)


def rope_order(rows, heads):
    # Same view and transpose as _unpermute_for_rope in conversion/muse_glimmer.py.
    return np.arange(rows).reshape(heads, 2, -1).swapaxes(1, 2).reshape(-1)


def check_rows(exe, path, name, toc):
    payload, entries, tables, config = toc
    entry = entries[name]
    n, width = entry["shape"]
    rows = sorted({0, 1, 63, 64, 127, 128, n // 3, n // 2, n - 2, n - 1})
    source = rows
    if name in (QUERY, KEY):
        heads = config["num_attention_heads" if name == QUERY else "num_key_value_heads"]
        source = rope_order(n, heads)[rows]
    expected = reference_rows(path, payload, entry, tables, source)
    with dump(exe, path, MATRICES[name], rows, 1) as stream:
        actual = read_rows(stream, len(rows), width)
    same = np.count_nonzero(actual.view("<u4") == expected.view("<u4"))
    error = np.max(np.abs(actual - expected))
    print(f"{MATRICES[name]} {entry['quant_fmt']} rows={rows} bitwise={same}/{actual.size} max_abs={error:.9g}", flush=True)
    # A fused multiply-add can change the last bit when adding the block center.
    np.testing.assert_allclose(actual, expected, rtol=3e-7, atol=1e-8, equal_nan=False)


def check_norms(exe, path, toc):
    payload, entries, _, config = toc
    expected = {}
    with path.open("rb") as f:
        for name, ggml_name in NORMS.items():
            entry = entries[name]
            f.seek(payload + entry["offset"])
            values = bf16(f.read(entry["length"]))
            expected[ggml_name] = values + 1 if name.endswith("layernorm.weight") else values
    expected["blk.10.attn_q_norm.weight"] = np.full(config["head_dim"], config["qk_scale_factor"], np.float32)
    expected["blk.10.attn_k_norm.weight"] = np.ones(config["head_dim"], np.float32)
    for name, values in expected.items():
        with dump(exe, path, name, [0], 1) as stream:
            actual = read_rows(stream, 1, values.size)[0]
        np.testing.assert_array_equal(actual.view("<u4"), values.view("<u4"))
        print(f"{name} bitwise={actual.size}/{actual.size}", flush=True)


def hadamard(size):
    h = np.ones((1, 1), np.float32)
    while len(h) < size:
        h = np.block([[h, h], [h, -h]])
    return h / np.float32(math.sqrt(size))


def check_sqnr(exe, path, name, toc, original):
    _, entries, _, config = toc
    entry = entries[name]
    n, width = entry["shape"]
    index = json.loads((original / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shard = original / index["weight_map"][name]
    group = entry["hadamard_group"]
    h = hadamard(group) if group else None
    signal, noise = 0.0, 0.0
    with shard.open("rb") as f, dump(exe, path, MATRICES[name], [0], n) as stream:
        length, = struct.unpack("<Q", f.read(8))
        tensor = json.loads(f.read(length))[name]
        if tensor["shape"] != [n, width] or tensor["dtype"] != "BF16":
            raise ValueError(f"{name}: unexpected safetensors shape or dtype")
        f.seek(8 + length + tensor["data_offsets"][0])
        chunk = 4 * config["head_dim"]
        for start in range(0, n, chunk):
            rows = min(chunk, n - start)
            ref = bf16(f.read(rows * width * 2)).reshape(rows, width)
            if name in (QUERY, KEY):
                ref = ref[rope_order(rows, rows // config["head_dim"])]
            actual = read_rows(stream, rows, width)
            if h is not None:
                actual = (actual.reshape(-1, group) @ h).reshape(rows, width)
            signal += np.sum(np.square(ref), dtype=np.float64)
            noise += np.sum(np.square(ref - actual), dtype=np.float64)
    sqnr = 10 * math.log10(signal / noise)
    delta = sqnr - entry["sqnr_db"]
    print(f"{name} all {n}x{width} Hadamard={group} SQNR={sqnr:.8f} dB TOC={entry['sqnr_db']:.8f} delta={delta:+.8f}", flush=True)
    # The encoder may compute SQNR before rounding centers and gravity to FP16.
    if not abs(delta) < 0.01:
        raise AssertionError(f"{name}: SQNR differs from the index by {delta:.8f} dB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--original", type=Path, help="HF directory for full SQNR checks on the first model")
    args = parser.parse_args()
    tested = set()
    for i, path in enumerate(args.models):
        print(path.name, flush=True)
        toc = read_toc(path)
        formats = {v["quant_fmt"] for k, v in toc[1].items() if k.startswith(LANG) or k == HEAD}
        for name in MATRICES:
            fmt = toc[1][name]["quant_fmt"]
            if fmt not in tested or (i == 0 and name in (QUERY, KEY, EMBED)):
                check_rows(args.exe, path, name, toc)
                tested.add(fmt)
        if i == 0:
            check_norms(args.exe, path, toc)
            tested.add("passthrough")
            if args.original:
                for name in (DOWN, QUERY, KEY, HEAD):
                    check_sqnr(args.exe, path, name, toc, args.original)
        if formats - tested:
            raise AssertionError(f"uncovered formats: {sorted(formats - tested)}")
    print(f"Verified formats: {sorted(tested)}")


if __name__ == "__main__":
    main()
