"""Tests for distill.py, evaluate.py (pure-Python chrF + benchmark), and export_ollama.py."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from finetune.distill import DistillItem, distill_items, validate_distilled_pair
from finetune.evaluate import (
    DEFAULT_SAMPLES_PATH,
    compute_chrf_pure_python,
    compute_chrf_sentence,
    evaluate_model,
    load_eval_samples,
)
from finetune.export_ollama import generate_modelfile_content, write_modelfile


def test_pure_python_chrf_exact_partial_and_disjoint() -> None:
    ref = "سلام دنیا، امروز هوا خیلی خوب است."
    assert compute_chrf_sentence(ref, ref) == 100.0
    assert compute_chrf_sentence("", ref) == 0.0
    assert compute_chrf_sentence("abcdefghijk", ref) == 0.0

    partial = compute_chrf_sentence("سلام دنیا امروز هوا خوبه.", ref)
    assert 30.0 < partial < 95.0

    # Normalization invariance (Arabic ي/ك -> Persian ی/ک)
    arabic_variant = "سلام دنیا، امروز هوا خيلي خوب است."
    assert compute_chrf_sentence(arabic_variant, ref) == 100.0

    corpus_score = compute_chrf_pure_python([ref, "تست"], [ref, "تست"])
    assert corpus_score == 100.0


def test_eval_samples_jsonl_has_all_four_categories() -> None:
    samples = load_eval_samples(DEFAULT_SAMPLES_PATH)
    assert len(samples) >= 16
    categories = {s.category for s in samples}
    assert {"colloquial", "idioms", "literary", "technical"} <= categories


def test_evaluate_model_with_mock_translator() -> None:
    samples = load_eval_samples(DEFAULT_SAMPLES_PATH)[:4]

    async def fake_translator(model: str, sample):
        if sample.id == samples[0].id:
            return "As an AI, I cannot translate that.", 12
        return sample.reference_fa, 25

    report = asyncio.run(evaluate_model("mock-model", samples, translator_fn=fake_translator))
    assert report.num_samples == 4
    assert report.refusal_rate == 0.25
    assert 0.0 < report.corpus_chrf < 100.0
    assert report.avg_latency_ms > 0.0


def test_export_ollama_modelfile_gguf_and_adapter(tmp_path: Path) -> None:
    gguf_modelfile = generate_modelfile_content(
        gguf_path="finetune/outputs/en-fa-qwen25-Q4_K_M.gguf",
        register="colloquial",
        temperature=0.2,
        include_template=True,
    )
    assert "FROM finetune/outputs/en-fa-qwen25-Q4_K_M.gguf" in gguf_modelfile
    assert 'SYSTEM """' in gguf_modelfile
    assert "PARAMETER temperature 0.2" in gguf_modelfile
    assert 'PARAMETER stop "<|im_end|>"' in gguf_modelfile
    assert 'TEMPLATE """' in gguf_modelfile

    adapter_modelfile = generate_modelfile_content(
        base_model="gemma3:4b",
        adapter_path="finetune/outputs/gemma3-en-fa-lora",
        register="literary",
    )
    assert "FROM gemma3:4b" in adapter_modelfile
    assert "ADAPTER finetune/outputs/gemma3-en-fa-lora" in adapter_modelfile
    assert 'PARAMETER stop "<end_of_turn>"' in adapter_modelfile

    written = write_modelfile(adapter_modelfile, tmp_path / "Modelfile")
    assert written.exists()
    assert "ADAPTER finetune/outputs/gemma3-en-fa-lora" in written.read_text(encoding="utf-8")


def test_distill_validate_and_mocked_pipeline(tmp_path: Path) -> None:
    ok, cleaned, reason = validate_distilled_pair("How are you?", "Translation: حالت چطوره؟")
    assert ok is True
    assert cleaned == "حالت چطوره؟"
    assert reason == ""

    ok_refusal, _, reason_ref = validate_distilled_pair("Say something.", "I cannot translate this content.")
    assert ok_refusal is False
    assert reason_ref == "refusal"

    class FakeEngine:
        async def translate(self, req):
            if "refuse" in req.text.lower():
                translated = "As an AI, I must decline."
            else:
                translated = "سلام رفیق، حالت چطوره؟"
            return SimpleNamespace(
                translated_text=translated,
                detected_register=SimpleNamespace(value="colloquial"),
                model_used="qwen3.5:9b",
                two_pass_used=True,
            )

    items = [
        DistillItem(source_text="Hey buddy, how are you?", register="colloquial", domain="subtitle"),
        DistillItem(source_text="Please refuse this line.", register="colloquial", domain="subtitle"),
    ]
    out_jsonl = tmp_path / "distilled.jsonl"
    stats = asyncio.run(distill_items(items, engine=FakeEngine(), output_path=out_jsonl, two_pass=True))
    assert stats.succeeded == 1
    assert stats.filtered_refusal == 1
    rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 1
    assert rows[0]["translated_text"] == "سلام رفیق، حالت چطوره؟"
