"""Prepare BF16 HuggingFace TranslateGemma-12B for text-only F16 GGUF conversion (Kaggle / Linux)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def strip_vision_from_hf_checkpoint(hf_dir: str | Path, out_dir: str | Path) -> dict[str, int]:
    """Extract text-only Gemma3 weights & config from multimodal google/translategemma-12b-it.

    Why: Removes unused SigLIP vision encoder (~0.85 GB) before F16 GGUF export so
    ``prune_gguf.py`` can then slice the F16 token_embd matrix to EN+FA cleanly.
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    src = Path(hf_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    config_path = src / "config.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    # Gemma3 multimodal checkpoints nest text hyperparameters under text_config
    text_cfg = cfg.get("text_config", cfg)
    text_cfg["architectures"] = ["Gemma3ForCausalLM"]
    text_cfg["model_type"] = "gemma3_text"
    (dst / "config.json").write_text(json.dumps(text_cfg, indent=2), encoding="utf-8")

    # Copy tokenizer and generation files untouched
    for fname in (
        "tokenizer.model",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.json",
    ):
        cand = src / fname
        if cand.is_file():
            shutil.copy2(cand, dst / fname)

    shards = sorted(src.glob("*.safetensors"))
    kept_tensors = 0
    dropped_vision = 0
    new_weight_map: dict[str, str] = {}

    for shard in shards:
        shard_out: dict[str, object] = {}
        with safe_open(str(shard), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                if key.startswith(("vision_tower.", "multi_modal_projector.")):
                    dropped_vision += 1
                    continue
                new_key = key.removeprefix("language_model.")
                shard_out[new_key] = reader.get_tensor(key)
                kept_tensors += 1
                new_weight_map[new_key] = shard.name
        if shard_out:
            save_file(shard_out, str(dst / shard.name))

    index_file = src / "model.safetensors.index.json"
    if index_file.is_file():
        old_idx = json.loads(index_file.read_text(encoding="utf-8"))
        new_idx = {
            "metadata": old_idx.get("metadata", {}),
            "weight_map": new_weight_map,
        }
        (dst / "model.safetensors.index.json").write_text(
            json.dumps(new_idx, indent=2),
            encoding="utf-8",
        )

    return {"kept_tensors": kept_tensors, "dropped_vision_tensors": dropped_vision}


def main() -> int:
    parser = argparse.ArgumentParser(description="Strip vision weights from HF translategemma-12b-it.")
    parser.add_argument("--hf-dir", required=True, help="Downloaded HF snapshot directory")
    parser.add_argument("--out-dir", required=True, help="Destination text-only HF directory")
    args = parser.parse_args()
    stats = strip_vision_from_hf_checkpoint(args.hf_dir, args.out_dir)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
