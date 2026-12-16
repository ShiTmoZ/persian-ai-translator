"""Tests for pure-Python GGUF surgery (vision stripping & lossless EN/FA vocabulary pruning)."""

from __future__ import annotations

import struct
from pathlib import Path

from finetune.model_surgery.prune_gguf import (
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_INT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    _align_up,
    _read_kv_value,
    _read_str,
    _write_kv_value,
    _write_str,
    GGUFMetaValue,
    prune_gguf_file,
)


def _build_synthetic_gguf(path: Path, n_embd: int = 32) -> tuple[list[str], dict[str, bytes]]:
    """Build a minimal valid GGUF v3 file with vision + LM tensors and multilingual vocab."""
    tokens: list[str] = ["<pad>", "<eos>", "<bos>", "<unk>"]
    ttypes: list[int] = [3, 3, 3, 2]
    # Keep total base tokens > 512 so prefix preservation (0..511) is exercised realistically
    for i in range(4, 105):
        tokens.append(f"<sp_{i}>")
        ttypes.append(3)
    tokens.append("<start_of_turn>")
    ttypes.append(3)
    tokens.append("<end_of_turn>")
    ttypes.append(3)
    for i in range(107, 512):
        tokens.append(f"<0x{i & 0xFF:02X}>")
        ttypes.append(6)

    # Normal EN, FA, Greek math, non-EN/FA foreign tokens, and [PAD*]
    extra_tokens = [
        ("\u2581hello", 1),
        ("\u2581سلام", 1),
        ("سلام", 1),
        ("می\u200cروم", 1),
        ("\u2581کتاب", 1),
        ("α", 1),
        ("περιπολούν", 1),   # Greek word -> must be pruned
        ("истерический", 1), # Cyrillic -> must be pruned
        ("你好", 1),          # CJK -> must be pruned
        ("hello", 1),
        ("کتاب", 1),
    ]
    for tok, tt in extra_tokens:
        tokens.append(tok)
        ttypes.append(tt)

    for i in range(100):
        tokens.append(f"[PAD{i}]")
        ttypes.append(4)

    n_vocab = len(tokens)
    scores = [float(-i) for i in range(n_vocab)]
    merges = [
        "\u2581 کتاب",
        "می \u200cروم",
        "你 好",
        "пе ри",
    ]
    # Note: make sure "▁" and "می" are in kept tokens for merge tests
    tokens[10] = "\u2581"
    ttypes[10] = 1
    tokens[11] = "می"
    ttypes[11] = 1
    tokens[12] = "\u200cروم"
    ttypes[12] = 1

    kvs: list[tuple[str, GGUFMetaValue]] = [
        ("general.architecture", GGUFMetaValue(GGUF_TYPE_STRING, "gemma3")),
        ("gemma3.vision.block_count", GGUFMetaValue(GGUF_TYPE_UINT32, 27)),
        ("gemma3.mm.tokens_per_image", GGUFMetaValue(GGUF_TYPE_UINT32, 256)),
        ("tokenizer.ggml.bos_token_id", GGUFMetaValue(GGUF_TYPE_UINT32, 2)),
        ("tokenizer.ggml.eos_token_id", GGUFMetaValue(GGUF_TYPE_UINT32, 1)),
        ("tokenizer.ggml.tokens", GGUFMetaValue(GGUF_TYPE_ARRAY, tokens, elem_type=GGUF_TYPE_STRING)),
        ("tokenizer.ggml.token_type", GGUFMetaValue(GGUF_TYPE_ARRAY, ttypes, elem_type=GGUF_TYPE_INT32)),
        ("tokenizer.ggml.merges", GGUFMetaValue(GGUF_TYPE_ARRAY, merges, elem_type=GGUF_TYPE_STRING)),
    ]
    # Add scores as float32 array (vtype 6)
    kvs.insert(
        7,
        ("tokenizer.ggml.scores", GGUFMetaValue(GGUF_TYPE_ARRAY, scores, elem_type=6)),
    )

    row_bytes = n_embd * 2  # F16 (ggml_type = 1)
    token_rows: dict[str, bytes] = {}
    emb_payload = bytearray()
    for idx, tok in enumerate(tokens):
        row = struct.pack(f"<{n_embd}H", *[(idx + j) % 65535 for j in range(n_embd)])
        token_rows[tok] = row
        emb_payload.extend(row)

    lm_weight = b"\xAA\xBB" * (n_embd * n_embd)
    vision_weight = b"\xCC\xDD" * (n_embd * 4)

    tensors = [
        ("blk.0.attn_q.weight", [n_embd, n_embd], 1, lm_weight),
        ("v.blk.0.attn_q.weight", [n_embd, 4], 1, vision_weight),
        ("mm.mm_soft_emb_norm.weight", [n_embd, 4], 1, vision_weight),
        ("token_embd.weight", [n_embd, n_vocab], 1, bytes(emb_payload)),
    ]

    with path.open("wb") as f:
        f.write(GGUF_MAGIC)
        f.write(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        for k, mv in kvs:
            _write_str(f, k)
            f.write(struct.pack("<I", mv.vtype))
            _write_kv_value(f, mv)

        off = 0
        offsets = []
        for name, dims, gtype, payload in tensors:
            off = _align_up(off, 32)
            _write_str(f, name)
            f.write(struct.pack("<I", len(dims)))
            f.write(struct.pack(f"<{len(dims)}Q", *dims))
            f.write(struct.pack("<IQ", gtype, off))
            offsets.append((off, payload))
            off += len(payload)

        pad_hdr = _align_up(f.tell(), 32) - f.tell()
        f.write(b"\x00" * pad_hdr)
        data_start = f.tell()
        for t_off, payload in offsets:
            cur = f.tell()
            if data_start + t_off > cur:
                f.write(b"\x00" * (data_start + t_off - cur))
            f.write(payload)

    return tokens, token_rows


def test_prune_gguf_strips_vision_and_prunes_vocab_losslessly(tmp_path: Path) -> None:
    src = tmp_path / "src.gguf"
    dst = tmp_path / "dst.gguf"
    n_embd = 32
    _, orig_rows = _build_synthetic_gguf(src, n_embd=n_embd)

    report = prune_gguf_file(src, dst, strip_vision=True, prune_vocab=True, pad_multiple=64)
    assert report["vision_tensors_removed"] == 2
    assert report["vision_kvs_removed"] == 2
    assert report["new_vocab"] % 64 == 0
    assert report["new_vocab"] < report["orig_vocab"]
    assert report["saved_bytes"] > 0

    # Parse back dst.gguf and verify exact structure and bit-identical embedding rows
    with dst.open("rb") as f:
        assert f.read(4) == GGUF_MAGIC
        ver, t_cnt, kv_cnt = struct.unpack("<IQQ", f.read(20))
        assert ver == 3
        assert t_cnt == 2

        kvs = {}
        for _ in range(kv_cnt):
            k = _read_str(f)
            (vt,) = struct.unpack("<I", f.read(4))
            kvs[k] = _read_kv_value(f, vt).value

        assert "gemma3.vision.block_count" not in kvs
        assert "gemma3.mm.tokens_per_image" not in kvs
        assert "gemma3.attention.layer_norm_rms_epsilon" in kvs
        assert "gemma3.rope.freq_base" in kvs
        assert kvs["tokenizer.ggml.bos_token_id"] == 2
        assert kvs["tokenizer.ggml.eos_token_id"] == 1

        new_tokens: list[str] = kvs["tokenizer.ggml.tokens"]
        assert len(new_tokens) == report["new_vocab"]
        assert "<start_of_turn>" in new_tokens and new_tokens[105] == "<start_of_turn>"
        assert "<end_of_turn>" in new_tokens and new_tokens[106] == "<end_of_turn>"
        assert "\u2581hello" in new_tokens
        assert "\u2581سلام" in new_tokens
        assert "می\u200cروم" in new_tokens
        assert "α" in new_tokens

        # Foreign-script non-EN/FA tokens must be completely gone
        assert "περιπολούν" not in new_tokens
        assert "истерический" not in new_tokens
        assert "你好" not in new_tokens

        # Only merges whose pieces and joined form survived should remain
        assert kvs["tokenizer.ggml.merges"] == ["\u2581 کتاب", "می \u200cروم"]

        tensor_map = {}
        for _ in range(t_cnt):
            name = _read_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            gt, off = struct.unpack("<IQ", f.read(12))
            tensor_map[name] = (dims, gt, off)

        assert "v.blk.0.attn_q.weight" not in tensor_map
        assert "mm.mm_soft_emb_norm.weight" not in tensor_map
        assert tensor_map["token_embd.weight"][0] == [n_embd, len(new_tokens)]

        data_start = _align_up(f.tell(), 32)
        emb_off = data_start + tensor_map["token_embd.weight"][2]
        row_bytes = n_embd * 2
        for check_tok in ("<bos>", "<start_of_turn>", "\u2581سلام", "α", "hello"):
            new_idx = new_tokens.index(check_tok)
            f.seek(emb_off + new_idx * row_bytes)
            assert f.read(row_bytes) == orig_rows[check_tok]
