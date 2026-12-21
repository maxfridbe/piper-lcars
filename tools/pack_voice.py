#!/usr/bin/env python3
"""Offline packer for piper-lcars embedded assets (Python stdlib only).

Converts:
  1. A piper1-gpl voice (.onnx + .onnx.json) -> assets/voice.bin
     (byte-shuffled IEEE-754 FP16 weights + FP32 biases/norms + raw deflate)
  2. CMUdict (cmudict.dict) -> assets/cmudict.bin
     (sorted front-coded words + 1-byte packed ARPABET phones + raw deflate)

Zero third-party Python dependencies required.
"""

import argparse
import json
import math
import pathlib
import struct
import sys
import zlib

# Must stay synchronized with src/g2p.rs SYMBOLS (alphabetical, 39 ARPABET phones).
ARPABET_SYMBOLS = [
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P",
    "R", "S", "SH", "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
]
SYM_TO_IDX = {s: i for i, s in enumerate(ARPABET_SYMBOLS)}

DT_FLOAT = 1


# ---------------------------------------------------------------------------
# Minimal ONNX protobuf reader (mirrors Remade-With-Rust/FFAI onnx.rs)
# ---------------------------------------------------------------------------

def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    out = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        out |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return out, pos
        shift += 7


def _iter_fields(buf: memoryview):
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field = tag >> 3
        wire = tag & 7
        if wire == 0:
            val, pos = _read_varint(buf, pos)
            yield field, wire, val
        elif wire == 1:
            val = struct.unpack_from("<Q", buf, pos)[0]
            pos += 8
            yield field, wire, val
        elif wire == 2:
            length, pos = _read_varint(buf, pos)
            yield field, wire, buf[pos : pos + length]
            pos += length
        elif wire == 5:
            val = struct.unpack_from("<I", buf, pos)[0]
            pos += 4
            yield field, wire, val
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")


def _to_i64(u: int) -> int:
    return u - (1 << 64) if u >= (1 << 63) else u


def _push_ints(out: list[int], wire: int, val) -> None:
    if wire == 0:
        out.append(_to_i64(val))
    elif wire == 2:
        pos = 0
        n = len(val)
        while pos < n:
            v, pos = _read_varint(val, pos)
            out.append(_to_i64(v))


def _parse_tensor(buf: memoryview):
    dims: list[int] = []
    data_type = 0
    name = ""
    raw = None
    floats: list[float] = []
    for field, wire, val in _iter_fields(buf):
        if field == 1:
            _push_ints(dims, wire, val)
        elif field == 2 and wire == 0:
            data_type = _to_i64(val)
        elif field == 4:
            if wire == 2:
                floats.extend(struct.unpack(f"<{len(val)//4}f", val))
            elif wire == 5:
                floats.append(struct.unpack("<f", struct.pack("<I", val))[0])
        elif field == 8 and wire == 2:
            name = bytes(val).decode("utf-8", errors="replace")
        elif field == 9 and wire == 2:
            raw = val
    if data_type != DT_FLOAT or not dims:
        return None
    if raw is not None:
        raw_bytes = bytes(raw)
        count = len(raw_bytes) // 4
        data = list(struct.unpack(f"<{count}f", raw_bytes))
    else:
        data = floats
    return name, dims, data


def _parse_attr(buf: memoryview) -> tuple[str, list[int]]:
    name = ""
    ints: list[int] = []
    for field, wire, val in _iter_fields(buf):
        if field == 1 and wire == 2:
            name = bytes(val).decode("utf-8", errors="replace")
        elif field == 3 and wire == 0:
            ints.append(_to_i64(val))
        elif field == 8:
            _push_ints(ints, wire, val)
    return name, ints


def _parse_node(buf: memoryview) -> dict:
    op_type = ""
    name = ""
    inputs: list[str] = []
    ints: dict[str, list[int]] = {}
    for field, wire, val in _iter_fields(buf):
        if field == 1 and wire == 2:
            inputs.append(bytes(val).decode("utf-8", errors="replace"))
        elif field == 3 and wire == 2:
            name = bytes(val).decode("utf-8", errors="replace")
        elif field == 4 and wire == 2:
            op_type = bytes(val).decode("utf-8", errors="replace")
        elif field == 5 and wire == 2:
            k, v = _parse_attr(val)
            if v:
                ints[k] = v
    return {"op_type": op_type, "name": name, "inputs": inputs, "ints": ints}


def parse_onnx_piper(onnx_bytes: bytes):
    mv = memoryview(onnx_bytes)
    graph_buf = None
    for field, wire, val in _iter_fields(mv):
        if field == 7 and wire == 2:
            graph_buf = val
            break
    if graph_buf is None:
        raise ValueError("No GraphProto in ONNX file")

    nodes = []
    initializers = []
    for field, wire, val in _iter_fields(graph_buf):
        if field == 1 and wire == 2:
            nodes.append(_parse_node(val))
        elif field == 5 and wire == 2:
            t = _parse_tensor(val)
            if t is not None:
                initializers.append(t)

    init_names = {t[0] for t in initializers}
    rename: dict[str, str] = {}
    exp_transform: set[str] = set()
    geometry: dict[str, tuple[int, int, int, int]] = {}

    def module_path(node_name: str, op_type: str) -> str:
        parts = [p for p in node_name.split("/") if p]
        if parts and parts[-1].startswith(op_type):
            parts.pop()
        return ".".join(parts)

    for node in nodes:
        op = node["op_type"]
        if op in ("Conv", "ConvTranspose"):
            base = module_path(node["name"], op)
            first = lambda k, d: max(0, node["ints"][k][0]) if k in node["ints"] else d
            geometry[base] = (
                1 if op == "ConvTranspose" else 0,
                first("strides", 1),
                first("pads", 0),
                first("dilations", 1),
            )
            weights = [i for i in node["inputs"] if i in init_names]
            for idx, inp in enumerate(weights):
                suffix = "weight" if idx == 0 else "bias"
                rename[inp] = f"{base}.{suffix}"
        elif op == "Gather" and node["name"] == "/enc_p/emb/Gather":
            for inp in node["inputs"]:
                if inp in init_names:
                    rename[inp] = "enc_p.emb.weight"
        elif op == "Mul" and node["name"] == "/dp/flows.0/Mul":
            for inp in node["inputs"]:
                if inp in init_names and inp.endswith("Exp_output_0"):
                    rename[inp] = "dp.flows.0.exp_neg_logs"
        elif op == "Exp" and node["name"] == "/dp/flows.0/Exp":
            for inp in node["inputs"]:
                if inp in init_names:
                    rename[inp] = "dp.flows.0.exp_neg_logs"
                    exp_transform.add(inp)

    tensors: dict[str, tuple[list[int], list[float]]] = {}
    for raw_name, dims, data in initializers:
        canonical = rename.get(raw_name, raw_name)
        if raw_name in exp_transform:
            data = [math.exp(v) for v in data]
        # Skip graph constants and dp.flows.1 (unused at inference).
        if canonical.startswith("onnx::") or canonical.startswith("/") or canonical.startswith("dp.flows.1."):
            continue
        if canonical in tensors:
            raise ValueError(f"Duplicate canonical tensor name: {canonical}")
        tensors[canonical] = (dims, data)

    # Also prune geometry for dp.flows.1
    geometry = {k: v for k, v in geometry.items() if not k.startswith("dp.flows.1.")}
    return tensors, geometry


def float_to_f16_bytes_shuffled(data: list[float]) -> bytes:
    """Convert floats to IEEE-754 binary16 and byte-shuffle (all high bytes then all low bytes)."""
    # Python 3.6+ struct 'e' is IEEE-754 binary16 (little-endian: [lo, hi]).
    clamped = [max(-65504.0, min(65504.0, x)) for x in data]
    packed = struct.pack(f"<{len(clamped)}e", *clamped)
    lo = packed[0::2]
    hi = packed[1::2]
    return hi + lo


def pack_voice(onnx_path: pathlib.Path, json_path: pathlib.Path, out_path: pathlib.Path, fp32_all: bool = False):
    tensors, geometry = parse_onnx_piper(onnx_path.read_bytes())
    cfg = json.loads(json_path.read_text(encoding="utf-8"))

    sample_rate = int(cfg["audio"]["sample_rate"])
    inf = cfg.get("inference", {})
    noise_scale = float(inf.get("noise_scale", 0.667))
    length_scale = float(inf.get("length_scale", 1.0))
    noise_w = float(inf.get("noise_w", 0.8))
    phoneme_id_map: dict[str, list[int]] = cfg["phoneme_id_map"]

    # Detect VITS structural dimensions from tensors.
    emb_dims = tensors["enc_p.emb.weight"][0]
    hidden = emb_dims[1]
    n_layers = 0
    while f"enc_p.encoder.attn_layers.{n_layers}.conv_q.weight" in tensors:
        n_layers += 1
    rel_k_dims = tensors["enc_p.encoder.attn_layers.0.emb_rel_k"][0]
    window = (rel_k_dims[1] - 1) // 2
    head_dim = rel_k_dims[2]
    heads = hidden // head_dim

    n_ups = 0
    while f"dec.ups.{n_ups}.weight" in tensors:
        n_ups += 1
    n_resblocks = 0
    while (
        f"dec.resblocks.{n_resblocks}.convs.0.weight" in tensors
        or f"dec.resblocks.{n_resblocks}.convs1.0.weight" in tensors
    ):
        n_resblocks += 1
    is_resblock1 = f"dec.resblocks.0.convs1.0.weight" in tensors
    resblock_type = 1 if is_resblock1 else 2

    buf = bytearray()
    # Header
    buf += struct.pack(
        "<IfffHHHHHH",
        sample_rate,
        noise_scale,
        length_scale,
        noise_w,
        hidden,
        heads,
        n_layers,
        window,
        n_ups,
        (n_resblocks << 2) | resblock_type,
    )

    # Phoneme ID map
    buf += struct.pack("<H", len(phoneme_id_map))
    for sym, ids in sorted(phoneme_id_map.items()):
        sym_b = sym.encode("utf-8")
        buf += struct.pack("<BB", len(sym_b), len(ids))
        buf += sym_b
        for i in ids:
            buf += struct.pack("<i", int(i))

    # Conv geometry
    buf += struct.pack("<H", len(geometry))
    for name, (tr, stride, pad, dil) in sorted(geometry.items()):
        nb = name.encode("utf-8")
        buf += struct.pack("<H", len(nb))
        buf += nb
        buf += struct.pack("<BHHH", tr, stride, pad, dil)

    # Tensors
    buf += struct.pack("<H", len(tensors))
    f16_count = 0
    f32_count = 0
    for name in sorted(tensors.keys()):
        dims, data = tensors[name]
        nb = name.encode("utf-8")
        # Keep tiny tensors (biases, layer norms, spline affine params, rel emb) in FP32;
        # pack large weight matrices (>4096 elements) as byte-shuffled FP16.
        use_fp16 = (not fp32_all) and (len(data) > 4096) and name.endswith(".weight")
        dtype = 1 if use_fp16 else 0
        buf += struct.pack("<H", len(nb))
        buf += nb
        buf += struct.pack("<BB", dtype, len(dims))
        for d in dims:
            buf += struct.pack("<I", d)
        if use_fp16:
            buf += float_to_f16_bytes_shuffled(data)
            f16_count += len(data)
        else:
            buf += struct.pack(f"<{len(data)}f", *data)
            f32_count += len(data)

    raw_bytes = bytes(buf)
    co = zlib.compressobj(level=9, wbits=-15)
    compressed = co.compress(raw_bytes) + co.flush()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # File header: magic (4) + version (u16) + flags (u16) + uncompressed_len (u32) + raw deflate stream
    final = b"PLCV" + struct.pack("<HHI", 1, 0, len(raw_bytes)) + compressed
    out_path.write_bytes(final)
    print(
        f"voice.bin: {len(tensors)} tensors ({f16_count:,} fp16 + {f32_count:,} fp32 params), "
        f"arch=h{hidden}/L{n_layers}/ups{n_ups}/rb{n_resblocks}(type{resblock_type})@{sample_rate}Hz, "
        f"raw={len(raw_bytes)/1e6:.2f} MB -> packed={len(final)/1e6:.2f} MB"
    )


def pack_cmudict(dict_path: pathlib.Path, out_path: pathlib.Path):
    entries: dict[str, bytes] = {}
    raw_text = dict_path.read_bytes().decode("latin-1")
    for line in raw_text.splitlines():
        line = line.split("#", 1)[0].strip()
        if " " not in line:
            continue
        word, phones_str = line.split(" ", 1)
        if "(" in word:
            continue
        word = word.lower()
        if word in entries:
            continue
        packed_phones = bytearray()
        ok = True
        for tok in phones_str.split():
            if tok and tok[-1] in "012":
                sym, stress = tok[:-1], int(tok[-1])
            else:
                sym, stress = tok, 0
            idx = SYM_TO_IDX.get(sym)
            if idx is None:
                ok = False
                break
            packed_phones.append(idx | (stress << 6))
        if ok and packed_phones and len(word.encode("utf-8")) <= 255 and len(packed_phones) <= 255:
            entries[word] = bytes(packed_phones)

    sorted_items = sorted(entries.items(), key=lambda kv: kv[0].encode("utf-8"))
    buf = bytearray()
    buf += struct.pack("<I", len(sorted_items))
    prev = b""
    for word, phones in sorted_items:
        wb = word.encode("utf-8")
        # Front-code shared prefix length (up to 255).
        prefix = 0
        limit = min(len(prev), len(wb), 255)
        while prefix < limit and prev[prefix] == wb[prefix]:
            prefix += 1
        suffix = wb[prefix:]
        buf += struct.pack("<BBB", prefix, len(suffix), len(phones))
        buf += suffix
        buf += phones
        prev = wb

    raw_bytes = bytes(buf)
    co = zlib.compressobj(level=9, wbits=-15)
    compressed = co.compress(raw_bytes) + co.flush()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final = b"PLCD" + struct.pack("<HHI", 1, 0, len(raw_bytes)) + compressed
    out_path.write_bytes(final)
    print(
        f"cmudict.bin: {len(sorted_items):,} entries, "
        f"raw={len(raw_bytes)/1e3:.1f} KB -> packed={len(final)/1e3:.1f} KB"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack piper1-gpl voice and CMUdict into compact embedded blobs.")
    ap.add_argument("--onnx", type=pathlib.Path, required=True, help="Path to Piper .onnx file")
    ap.add_argument("--config", type=pathlib.Path, required=True, help="Path to Piper .onnx.json file")
    ap.add_argument("--cmudict", type=pathlib.Path, help="Optional path to cmudict.dict")
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("assets"), help="Output assets directory")
    ap.add_argument("--fp32", action="store_true", help="Keep all tensors in FP32 (for oracle testing)")
    args = ap.parse_args()

    pack_voice(args.onnx, args.config, args.out_dir / "voice.bin", fp32_all=args.fp32)
    if args.cmudict:
        pack_cmudict(args.cmudict, args.out_dir / "cmudict.bin")
    return 0


if __name__ == "__main__":
    sys.exit(main())
