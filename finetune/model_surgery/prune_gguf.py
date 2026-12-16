"""Pure-Python lossless GGUF surgery tool: strips vision encoders and prunes vocabulary to EN/FA."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
COPY_CHUNK_BYTES = 8 * 1024 * 1024

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCT: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

# ggml_type -> (block_elements, block_byte_size)
GGML_TYPE_INFO: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
}

_GREEK_MATH_CHARS = frozenset(
    "αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
)

_ALLOWED_EXTRA_CODEPOINTS = frozenset(
    {
        0x2581,  # SentencePiece space marker '▁'
        0x200C,  # ZWNJ (نیم‌فاصله)
        0x200D,  # ZWJ
        0x00A0,  # NBSP
        0x00AB,  # «
        0x00BB,  # »
        0x2013,  # –
        0x2014,  # —
        0x2018,  # ‘
        0x2019,  # ’
        0x201C,  # “
        0x201D,  # ”
        0x2022,  # •
        0x2026,  # …
        0x00B0,  # °
        0x00B1,  # ±
        0x00D7,  # ×
        0x00F7,  # ÷
        0x2264,  # ≤
        0x2265,  # ≥
        0x2260,  # ≠
        0x2248,  # ≈
        0x221E,  # ∞
        0x221A,  # √
        0x00A7,  # §
        0x00A9,  # ©
        0x00AE,  # ®
        0x2122,  # ™
        0x20AC,  # €
        0x00A3,  # £
    }
)

_VISION_TENSOR_PREFIXES = ("v.", "mm.", "vision.")
_VISION_KV_PREFIXES = ("gemma3.vision.", "gemma3.mm.", "clip.")
_VOCAB_TENSOR_NAMES = {"token_embd.weight", "output.weight"}
_TOKEN_ID_KV_KEYS = {
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.seperator_token_id",
    "tokenizer.ggml.separator_token_id",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.eom_token_id",
}


@dataclass
class GGUFMetaValue:
    """Typed GGUF metadata value wrapper so exact binary types survive roundtrip."""

    vtype: int
    value: Any
    elem_type: int | None = None


@dataclass
class GGUFTensorInfo:
    """Descriptor for one tensor inside a GGUF file."""

    name: str
    dims: list[int]
    ggml_type: int
    offset: int
    nbytes: int = 0


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def _tensor_nbytes(dims: list[int], ggml_type: int) -> int:
    if ggml_type not in GGML_TYPE_INFO:
        raise ValueError(f"Unsupported ggml_type={ggml_type}")
    if not dims:
        return 0
    blck_elems, type_size = GGML_TYPE_INFO[ggml_type]
    ne0 = dims[0]
    if ne0 % blck_elems != 0:
        raise ValueError(f"Dimension ne0={ne0} not divisible by block size {blck_elems} for ggml_type={ggml_type}")
    row_bytes = (ne0 // blck_elems) * type_size
    outer = 1
    for d in dims[1:]:
        outer *= d
    return row_bytes * outer


def _read_exact(fp: BinaryIO, n: int) -> bytes:
    data = fp.read(n)
    if len(data) != n:
        raise EOFError(f"Expected {n} bytes, got {len(data)}")
    return data


def _read_str(fp: BinaryIO) -> str:
    (n,) = struct.unpack("<Q", _read_exact(fp, 8))
    return _read_exact(fp, n).decode("utf-8", errors="surrogatepass")


def _write_str(fp: BinaryIO, text: str) -> None:
    raw = text.encode("utf-8", errors="surrogatepass")
    fp.write(struct.pack("<Q", len(raw)))
    fp.write(raw)


def _read_scalar(fp: BinaryIO, vtype: int) -> Any:
    fmt, size = _SCALAR_STRUCT[vtype]
    return struct.unpack(fmt, _read_exact(fp, size))[0]


def _write_scalar(fp: BinaryIO, vtype: int, value: Any) -> None:
    fmt, _ = _SCALAR_STRUCT[vtype]
    fp.write(struct.pack(fmt, value))


def _read_kv_value(fp: BinaryIO, vtype: int) -> GGUFMetaValue:
    if vtype == GGUF_TYPE_STRING:
        return GGUFMetaValue(vtype=vtype, value=_read_str(fp))
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fp, 12))
        if elem_type == GGUF_TYPE_STRING:
            items = [_read_str(fp) for _ in range(count)]
        elif elem_type in _SCALAR_STRUCT:
            fmt_char, elem_size = _SCALAR_STRUCT[elem_type]
            raw = _read_exact(fp, count * elem_size)
            items = list(struct.unpack("<" + fmt_char[1:] * count, raw)) if count else []
        elif elem_type == GGUF_TYPE_ARRAY:
            items = [_read_kv_value(fp, GGUF_TYPE_ARRAY) for _ in range(count)]
        else:
            raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
        return GGUFMetaValue(vtype=GGUF_TYPE_ARRAY, value=items, elem_type=elem_type)
    if vtype in _SCALAR_STRUCT:
        return GGUFMetaValue(vtype=vtype, value=_read_scalar(fp, vtype))
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _write_kv_value(fp: BinaryIO, meta: GGUFMetaValue) -> None:
    if meta.vtype == GGUF_TYPE_STRING:
        _write_str(fp, str(meta.value))
        return
    if meta.vtype == GGUF_TYPE_ARRAY:
        assert meta.elem_type is not None
        items = meta.value
        fp.write(struct.pack("<IQ", meta.elem_type, len(items)))
        if meta.elem_type == GGUF_TYPE_STRING:
            for s in items:
                _write_str(fp, str(s))
        elif meta.elem_type in _SCALAR_STRUCT:
            fmt_char, _ = _SCALAR_STRUCT[meta.elem_type]
            if items:
                fp.write(struct.pack("<" + fmt_char[1:] * len(items), *items))
        elif meta.elem_type == GGUF_TYPE_ARRAY:
            for sub in items:
                _write_kv_value(fp, sub)
        else:
            raise ValueError(f"Unsupported GGUF array element type: {meta.elem_type}")
        return
    _write_scalar(fp, meta.vtype, meta.value)


def is_allowed_en_fa_char(ch: str) -> bool:
    """Return True if char belongs to ASCII/English, Persian/Arabic, or shared punctuation."""
    cp = ord(ch)
    if cp <= 0x007F:
        return True
    if 0x0600 <= cp <= 0x06FF:
        return True
    if 0xFB50 <= cp <= 0xFDFF or 0xFE70 <= cp <= 0xFEFF:
        return True
    return cp in _ALLOWED_EXTRA_CODEPOINTS


def is_kept_vocab_token(token: str, token_type: int, index: int, *, preserve_prefix_count: int = 512) -> bool:
    """Decide whether a token should survive EN/FA vocabulary pruning."""
    if index < preserve_prefix_count:
        return True
    if token_type != 1:
        # Defer [PAD*] tokens so we can use exact count for TensorCore padding alignment
        if token.startswith("[PAD") and token_type == 4:
            return False
        return True
    if not token:
        return False
    if all(is_allowed_en_fa_char(ch) for ch in token):
        return True
    stripped = token.lstrip("\u2581")
    if len(stripped) == 1 and stripped in _GREEK_MATH_CHARS:
        return True
    return False


def build_kept_vocab_indices(
    tokens: list[str],
    token_types: list[int],
    *,
    pad_multiple: int = 64,
    preserve_prefix_count: int = 512,
) -> list[int]:
    """Build sorted kept token indices padded to a multiple of pad_multiple."""
    n_vocab = len(tokens)
    kept: list[int] = []
    pad_candidates: list[int] = []

    for idx, tok in enumerate(tokens):
        ttype = token_types[idx] if idx < len(token_types) else 1
        if is_kept_vocab_token(tok, ttype, idx, preserve_prefix_count=min(preserve_prefix_count, n_vocab)):
            kept.append(idx)
        elif tok.startswith("[PAD") and ttype == 4:
            pad_candidates.append(idx)

    if pad_multiple > 1:
        rem = len(kept) % pad_multiple
        if rem != 0:
            needed = pad_multiple - rem
            if len(pad_candidates) >= needed:
                kept.extend(pad_candidates[-needed:])
            else:
                # Fallback: keep all pad candidates plus tail tokens until aligned
                kept_set = set(kept)
                for idx in pad_candidates:
                    if idx not in kept_set:
                        kept.append(idx)
                        kept_set.add(idx)
                for idx in range(n_vocab - 1, -1, -1):
                    if len(kept) % pad_multiple == 0:
                        break
                    if idx not in kept_set:
                        kept.append(idx)
                        kept_set.add(idx)

    kept.sort()
    return kept


def _ensure_gemma3_llama_cpp_compat(
    kvs: dict[str, GGUFMetaValue],
    kv_order: list[str],
) -> list[str]:
    """Backfill llama.cpp-required Gemma3 KV keys when an Ollama native GGUF omits them."""
    arch_meta = kvs.get("general.architecture")
    if arch_meta is None or str(arch_meta.value) != "gemma3":
        return []
    defaults: list[tuple[str, GGUFMetaValue]] = [
        ("gemma3.attention.layer_norm_rms_epsilon", GGUFMetaValue(GGUF_TYPE_FLOAT32, 1e-6)),
        ("gemma3.rope.freq_base", GGUFMetaValue(GGUF_TYPE_FLOAT32, 1000000.0)),
        ("gemma3.rope.scaling.factor", GGUFMetaValue(GGUF_TYPE_FLOAT32, 8.0)),
        ("gemma3.rope.scaling.type", GGUFMetaValue(GGUF_TYPE_STRING, "linear")),
    ]
    added: list[str] = []
    for key, mv in defaults:
        if key not in kvs:
            kvs[key] = mv
            kv_order.append(key)
            added.append(key)
    return added


def prune_gguf_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    strip_vision: bool = True,
    prune_vocab: bool = True,
    pad_multiple: int = 64,
    ensure_llama_cpp_compat: bool = True,
) -> dict[str, Any]:
    """Stream-copy a GGUF v3 file with optional vision removal and lossless EN/FA vocab pruning."""
    src_path = Path(input_path)
    dst_path = Path(output_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    src_size = src_path.stat().st_size

    with src_path.open("rb") as src:
        magic = _read_exact(src, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r} in {src_path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(src, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")

        kvs: dict[str, GGUFMetaValue] = {}
        kv_order: list[str] = []
        for _ in range(kv_count):
            key = _read_str(src)
            (vtype,) = struct.unpack("<I", _read_exact(src, 4))
            kvs[key] = _read_kv_value(src, vtype)
            kv_order.append(key)

        tensors: list[GGUFTensorInfo] = []
        for _ in range(tensor_count):
            name = _read_str(src)
            (n_dims,) = struct.unpack("<I", _read_exact(src, 4))
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(src, 8 * n_dims)))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(src, 12))
            tensors.append(
                GGUFTensorInfo(
                    name=name,
                    dims=dims,
                    ggml_type=ggml_type,
                    offset=offset,
                    nbytes=_tensor_nbytes(dims, ggml_type),
                )
            )

        alignment = int(kvs["general.alignment"].value) if "general.alignment" in kvs else DEFAULT_ALIGNMENT
        data_offset = _align_up(src.tell(), alignment)

        # 1. Decide kept tensors and metadata keys
        kept_tensors: list[GGUFTensorInfo] = []
        vision_tensors_removed = 0
        for t in tensors:
            if strip_vision and t.name.startswith(_VISION_TENSOR_PREFIXES):
                vision_tensors_removed += 1
                continue
            kept_tensors.append(
                GGUFTensorInfo(
                    name=t.name,
                    dims=list(t.dims),
                    ggml_type=t.ggml_type,
                    offset=t.offset,
                    nbytes=t.nbytes,
                )
            )

        new_kvs: dict[str, GGUFMetaValue] = {}
        new_kv_order: list[str] = []
        vision_kvs_removed = 0
        for k in kv_order:
            if strip_vision and k.startswith(_VISION_KV_PREFIXES):
                vision_kvs_removed += 1
                continue
            new_kvs[k] = kvs[k]
            new_kv_order.append(k)

        # 2. Prune vocabulary metadata & resize embedding tensor descriptor
        tokens_meta = new_kvs.get("tokenizer.ggml.tokens")
        orig_vocab = len(tokens_meta.value) if tokens_meta is not None else 0
        new_vocab = orig_vocab
        kept_indices: list[int] | None = None
        merges_orig = len(new_kvs["tokenizer.ggml.merges"].value) if "tokenizer.ggml.merges" in new_kvs else 0
        merges_kept = merges_orig

        if prune_vocab and tokens_meta is not None and orig_vocab > 0:
            tokens: list[str] = list(tokens_meta.value)
            ttypes_meta = new_kvs.get("tokenizer.ggml.token_type")
            ttypes = list(ttypes_meta.value) if ttypes_meta is not None else [1] * orig_vocab

            kept_indices = build_kept_vocab_indices(
                tokens,
                ttypes,
                pad_multiple=pad_multiple,
                preserve_prefix_count=min(512, orig_vocab),
            )
            new_vocab = len(kept_indices)
            old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_indices)}
            kept_token_set = {tokens[i] for i in kept_indices}

            new_kvs["tokenizer.ggml.tokens"] = GGUFMetaValue(
                vtype=GGUF_TYPE_ARRAY,
                elem_type=GGUF_TYPE_STRING,
                value=[tokens[i] for i in kept_indices],
            )
            if "tokenizer.ggml.scores" in new_kvs:
                scores = new_kvs["tokenizer.ggml.scores"].value
                new_kvs["tokenizer.ggml.scores"] = GGUFMetaValue(
                    vtype=GGUF_TYPE_ARRAY,
                    elem_type=new_kvs["tokenizer.ggml.scores"].elem_type,
                    value=[scores[i] for i in kept_indices],
                )
            if "tokenizer.ggml.token_type" in new_kvs:
                new_kvs["tokenizer.ggml.token_type"] = GGUFMetaValue(
                    vtype=GGUF_TYPE_ARRAY,
                    elem_type=new_kvs["tokenizer.ggml.token_type"].elem_type,
                    value=[ttypes[i] for i in kept_indices],
                )
            if "tokenizer.ggml.merges" in new_kvs:
                old_merges = new_kvs["tokenizer.ggml.merges"].value
                filtered_merges = []
                for m in old_merges:
                    parts = str(m).split(" ")
                    if (
                        len(parts) == 2
                        and parts[0] in kept_token_set
                        and parts[1] in kept_token_set
                        and (parts[0] + parts[1]) in kept_token_set
                    ):
                        filtered_merges.append(m)
                merges_kept = len(filtered_merges)
                new_kvs["tokenizer.ggml.merges"] = GGUFMetaValue(
                    vtype=GGUF_TYPE_ARRAY,
                    elem_type=GGUF_TYPE_STRING,
                    value=filtered_merges,
                )

            for id_key in _TOKEN_ID_KV_KEYS:
                if id_key in new_kvs:
                    old_id = int(new_kvs[id_key].value)
                    if old_id in old_to_new:
                        new_kvs[id_key] = GGUFMetaValue(vtype=new_kvs[id_key].vtype, value=old_to_new[old_id])

            for t in kept_tensors:
                if t.name in _VOCAB_TENSOR_NAMES and len(t.dims) == 2 and t.dims[1] == orig_vocab:
                    t.dims[1] = new_vocab

        # Update parameter count metadata cleanly if present
        if "general.parameter_count" in new_kvs:
            param_total = sum(math.prod(t.dims) for t in kept_tensors)
            new_kvs["general.parameter_count"] = GGUFMetaValue(
                vtype=new_kvs["general.parameter_count"].vtype,
                value=param_total,
            )

        compat_keys_added: list[str] = []
        if ensure_llama_cpp_compat:
            compat_keys_added = _ensure_gemma3_llama_cpp_compat(new_kvs, new_kv_order)

        # 3. Compute new contiguous aligned offsets and exact write sizes
        out_tensors_plan: list[tuple[GGUFTensorInfo, int, int]] = []
        running_offset = 0
        for t in kept_tensors:
            running_offset = _align_up(running_offset, alignment)
            new_nbytes = _tensor_nbytes(t.dims, t.ggml_type)
            out_tensors_plan.append((t, running_offset, new_nbytes))
            running_offset += new_nbytes

        # 4. Write new GGUF header, metadata, tensor headers, and stream-copy weights
        with dst_path.open("wb") as dst:
            dst.write(GGUF_MAGIC)
            dst.write(struct.pack("<IQQ", version, len(out_tensors_plan), len(new_kv_order)))

            for k in new_kv_order:
                meta = new_kvs[k]
                _write_str(dst, k)
                dst.write(struct.pack("<I", meta.vtype))
                _write_kv_value(dst, meta)

            for t, new_off, _ in out_tensors_plan:
                _write_str(dst, t.name)
                dst.write(struct.pack("<I", len(t.dims)))
                dst.write(struct.pack(f"<{len(t.dims)}Q", *t.dims))
                dst.write(struct.pack("<IQ", t.ggml_type, new_off))

            cur_pos = dst.tell()
            padded_header = _align_up(cur_pos, alignment)
            if padded_header > cur_pos:
                dst.write(b"\x00" * (padded_header - cur_pos))
            out_data_start = dst.tell()

            for t, new_off, new_nbytes in out_tensors_plan:
                # Pad up to tensor's aligned offset
                target_file_pos = out_data_start + new_off
                now_pos = dst.tell()
                if target_file_pos > now_pos:
                    dst.write(b"\x00" * (target_file_pos - now_pos))

                src_abs_off = data_offset + t.offset
                if (
                    kept_indices is not None
                    and t.name in _VOCAB_TENSOR_NAMES
                    and t.nbytes != new_nbytes
                ):
                    if t.nbytes % orig_vocab != 0:
                        raise ValueError(f"Tensor {t.name} byte size {t.nbytes} not divisible by orig_vocab={orig_vocab}")
                    row_bytes = t.nbytes // orig_vocab
                    # Group contiguous kept row spans so I/O stays fast
                    span_start = kept_indices[0]
                    span_prev = span_start
                    for idx in kept_indices[1:]:
                        if idx == span_prev + 1:
                            span_prev = idx
                        else:
                            src.seek(src_abs_off + span_start * row_bytes)
                            _copy_exact_bytes(src, dst, (span_prev - span_start + 1) * row_bytes)
                            span_start = idx
                            span_prev = idx
                    src.seek(src_abs_off + span_start * row_bytes)
                    _copy_exact_bytes(src, dst, (span_prev - span_start + 1) * row_bytes)
                else:
                    src.seek(src_abs_off)
                    _copy_exact_bytes(src, dst, t.nbytes)

    dst_size = dst_path.stat().st_size
    return {
        "input_path": str(src_path),
        "output_path": str(dst_path),
        "orig_size_bytes": src_size,
        "new_size_bytes": dst_size,
        "saved_bytes": src_size - dst_size,
        "orig_vocab": orig_vocab,
        "new_vocab": new_vocab,
        "vocab_reduction_pct": round((1 - new_vocab / orig_vocab) * 100, 2) if orig_vocab else 0.0,
        "vision_tensors_removed": vision_tensors_removed,
        "vision_kvs_removed": vision_kvs_removed,
        "compat_keys_added": compat_keys_added,
        "kept_tensors": len(out_tensors_plan),
        "merges_orig": merges_orig,
        "merges_kept": merges_kept,
    }


def _copy_exact_bytes(src: BinaryIO, dst: BinaryIO, total_bytes: int) -> None:
    remaining = total_bytes
    while remaining > 0:
        chunk = src.read(min(COPY_CHUNK_BYTES, remaining))
        if not chunk:
            raise EOFError(f"Unexpected EOF while copying {total_bytes} bytes ({remaining} remaining)")
        dst.write(chunk)
        remaining -= len(chunk)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lossless GGUF vision stripping & EN/FA vocabulary pruning.")
    parser.add_argument("--input", required=True, help="Source GGUF file path")
    parser.add_argument("--output", required=True, help="Destination pruned GGUF file path")
    parser.add_argument("--no-strip-vision", action="store_true", help="Keep vision tensors/metadata")
    parser.add_argument("--no-prune-vocab", action="store_true", help="Keep full tokenizer vocabulary")
    parser.add_argument("--pad-multiple", type=int, default=64, help="Pad kept vocab size to a multiple of N")
    parser.add_argument("--report", default="", help="Optional JSON report output path")
    args = parser.parse_args(argv)

    report = prune_gguf_file(
        args.input,
        args.output,
        strip_vision=not args.no_strip_vision,
        prune_vocab=not args.no_prune_vocab,
        pad_multiple=args.pad_multiple,
    )
    if args.report:
        rep_path = Path(args.report)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
