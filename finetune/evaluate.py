"""EN->FA benchmark evaluator across Ollama models.

Computes chrF (using sacrebleu if installed, with a pure-Python chrF fallback),
refusal rate, latency metrics, per-category breakdown, and optional LLM-as-a-judge score.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

import httpx

from finetune.dataset_builder import (
    build_system_prompt,
    build_user_prompt,
    is_refusal_text,
    normalize_persian,
)

logger = logging.getLogger(__name__)

DEFAULT_SAMPLES_PATH = Path("finetune/eval_samples.jsonl")


@dataclass
class EvalSample:
    """Single curated EN->FA benchmark sample."""

    id: str
    category: str
    register: str
    domain: str
    source_text: str
    reference_fa: str
    context_before: list[str] = field(default_factory=list)


@dataclass
class SampleResult:
    """Per-sample model output and scores."""

    id: str
    category: str
    source_text: str
    reference_fa: str
    hypothesis_fa: str
    chrf: float
    refused: bool
    latency_ms: int
    judge_score: float | None = None


@dataclass
class ModelEvalReport:
    """Aggregated evaluation summary for a single model."""

    model: str
    num_samples: int
    corpus_chrf: float
    mean_sample_chrf: float
    chrf_backend: str
    refusal_rate: float
    avg_latency_ms: float
    p95_latency_ms: float
    avg_judge_score: float | None = None
    category_chrf: dict[str, float] = field(default_factory=dict)
    samples: list[SampleResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


def _extract_char_ngrams(text: str, n: int, *, ignore_whitespace: bool = True) -> Counter[str]:
    cleaned = re.sub(r"\s+", "", text) if ignore_whitespace else text
    if len(cleaned) < n:
        return Counter()
    return Counter(cleaned[i : i + n] for i in range(len(cleaned) - n + 1))


def compute_chrf_sentence(
    hypothesis: str,
    reference: str,
    *,
    char_order: int = 6,
    beta: float = 2.0,
    ignore_whitespace: bool = True,
) -> float:
    """Pure-Python sentence-level chrF score in [0.0, 100.0] (Popovic 2015)."""
    hyp = normalize_persian(hypothesis)
    ref = normalize_persian(reference)
    if not hyp and not ref:
        return 100.0
    if not hyp or not ref:
        return 0.0

    beta_sq = beta * beta
    order_scores: list[float] = []
    max_order = min(char_order, max(len(re.sub(r"\s+", "", hyp)), len(re.sub(r"\s+", "", ref))))
    effective_order = max(1, min(char_order, max_order))

    for n in range(1, effective_order + 1):
        hyp_ngrams = _extract_char_ngrams(hyp, n, ignore_whitespace=ignore_whitespace)
        ref_ngrams = _extract_char_ngrams(ref, n, ignore_whitespace=ignore_whitespace)
        total_hyp = sum(hyp_ngrams.values())
        total_ref = sum(ref_ngrams.values())
        if total_hyp == 0 or total_ref == 0:
            order_scores.append(0.0)
            continue

        matches = sum((hyp_ngrams & ref_ngrams).values())
        if matches == 0:
            order_scores.append(0.0)
            continue

        precision = matches / total_hyp
        recall = matches / total_ref
        f_score = (1.0 + beta_sq) * precision * recall / (beta_sq * precision + recall)
        order_scores.append(f_score)

    if not order_scores:
        return 0.0
    return round(100.0 * (sum(order_scores) / len(order_scores)), 4)


def compute_chrf_pure_python(
    hypotheses: Sequence[str],
    references: Sequence[str],
    *,
    char_order: int = 6,
    beta: float = 2.0,
    ignore_whitespace: bool = True,
) -> float:
    """Pure-Python corpus-level chrF score in [0.0, 100.0] (micro-averaged n-gram F-beta)."""
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have equal length.")
    if not hypotheses:
        return 0.0

    beta_sq = beta * beta
    total_f = 0.0
    valid_orders = 0

    for n in range(1, char_order + 1):
        matches_sum = 0
        hyp_sum = 0
        ref_sum = 0
        for hyp_raw, ref_raw in zip(hypotheses, references):
            hyp_ng = _extract_char_ngrams(normalize_persian(hyp_raw), n, ignore_whitespace=ignore_whitespace)
            ref_ng = _extract_char_ngrams(normalize_persian(ref_raw), n, ignore_whitespace=ignore_whitespace)
            matches_sum += sum((hyp_ng & ref_ng).values())
            hyp_sum += sum(hyp_ng.values())
            ref_sum += sum(ref_ng.values())

        if hyp_sum == 0 and ref_sum == 0:
            continue
        valid_orders += 1
        if matches_sum == 0 or hyp_sum == 0 or ref_sum == 0:
            continue
        precision = matches_sum / hyp_sum
        recall = matches_sum / ref_sum
        f_score = (1.0 + beta_sq) * precision * recall / (beta_sq * precision + recall)
        total_f += f_score

    if valid_orders == 0:
        return 0.0
    return round(100.0 * (total_f / valid_orders), 4)


def compute_corpus_chrf(hypotheses: Sequence[str], references: Sequence[str]) -> tuple[float, str]:
    """Compute corpus chrF using sacrebleu if installed, else pure-Python fallback."""
    norm_hyps = [normalize_persian(h) for h in hypotheses]
    norm_refs = [normalize_persian(r) for r in references]
    try:
        from sacrebleu.metrics import CHRF

        metric = CHRF(char_order=6, word_order=0, beta=2)
        score = float(metric.corpus_score(norm_hyps, [norm_refs]).score)
        return round(score, 4), "sacrebleu"
    except ImportError:
        return compute_chrf_pure_python(norm_hyps, norm_refs), "pure_python"


def load_eval_samples(path: str | Path = DEFAULT_SAMPLES_PATH) -> list[EvalSample]:
    """Load curated EN->FA evaluation samples from JSONL."""
    sample_path = Path(path)
    if not sample_path.exists():
        raise FileNotFoundError(f"Eval samples file not found: {sample_path}")

    samples: list[EvalSample] = []
    with sample_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            samples.append(
                EvalSample(
                    id=str(obj.get("id") or f"sample-{idx:02d}"),
                    category=str(obj.get("category") or "general"),
                    register=str(obj.get("register") or "auto"),
                    domain=str(obj.get("domain") or "general"),
                    source_text=str(obj["source_text"]),
                    reference_fa=str(obj["reference_fa"]),
                    context_before=list(obj.get("context_before") or []),
                )
            )
    return samples


async def _ollama_translate(
    client: httpx.AsyncClient,
    ollama_url: str,
    model: str,
    sample: EvalSample,
    temperature: float = 0.25,
) -> tuple[str, int]:
    system_prompt = build_system_prompt(sample.register, domain=sample.domain)
    user_prompt = build_user_prompt(
        sample.source_text,
        register=sample.register,
        domain=sample.domain,
        context_before=sample.context_before,
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {"temperature": temperature},
    }
    t0 = time.perf_counter()
    resp = await client.post(f"{ollama_url.rstrip('/')}/api/chat", json=payload)
    resp.raise_for_status()
    latency_ms = int((time.perf_counter() - t0) * 1000)
    data = resp.json()
    content = str(data.get("message", {}).get("content", "")).strip()
    return content, latency_ms


async def _ollama_judge_score(
    client: httpx.AsyncClient,
    ollama_url: str,
    judge_model: str,
    sample: EvalSample,
    hypothesis: str,
) -> float | None:
    prompt = (
        "Score the Persian translation from 1 to 10 (10 = accurate, natural, idiom-aware, exact register).\n"
        f"English Source ({sample.register}): {sample.source_text}\n"
        f"Reference Persian: {sample.reference_fa}\n"
        f"Candidate Persian: {hypothesis}\n"
        'Respond ONLY with JSON: {"score": <number 1-10>}'
    )
    payload = {
        "model": judge_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.0},
    }
    try:
        resp = await client.post(f"{ollama_url.rstrip('/')}/api/chat", json=payload)
        resp.raise_for_status()
        content = str(resp.json().get("message", {}).get("content", "")).strip()
        match = re.search(r"(\d+(?:\.\d+)?)", content)
        if match:
            val = float(match.group(1))
            return max(1.0, min(10.0, val))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Judge evaluation failed for %s: %s", sample.id, exc)
    return None


TranslatorFn = Callable[[str, EvalSample], Awaitable[tuple[str, int]]]


async def evaluate_model(
    model: str,
    samples: Sequence[EvalSample],
    *,
    ollama_url: str = "http://127.0.0.1:11434",
    temperature: float = 0.25,
    timeout_seconds: float = 120.0,
    judge_model: str | None = None,
    translator_fn: TranslatorFn | None = None,
) -> ModelEvalReport:
    """Evaluate a single model over the curated EN->FA benchmark."""
    sample_results: list[SampleResult] = []
    latencies: list[int] = []
    hyps: list[str] = []
    refs: list[str] = []
    judge_scores: list[float] = []

    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        for sample in samples:
            if translator_fn is not None:
                raw_hyp, latency_ms = await translator_fn(model, sample)
            else:
                raw_hyp, latency_ms = await _ollama_translate(
                    client, ollama_url, model, sample, temperature=temperature
                )

            norm_hyp = normalize_persian(raw_hyp)
            norm_ref = normalize_persian(sample.reference_fa)
            refused = is_refusal_text(raw_hyp, sample.source_text) or is_refusal_text(norm_hyp, sample.source_text)
            sent_chrf = compute_chrf_sentence(norm_hyp, norm_ref)

            judge_score: float | None = None
            if judge_model and not refused and translator_fn is None:
                judge_score = await _ollama_judge_score(client, ollama_url, judge_model, sample, norm_hyp)
                if judge_score is not None:
                    judge_scores.append(judge_score)

            hyps.append(norm_hyp)
            refs.append(norm_ref)
            latencies.append(latency_ms)
            sample_results.append(
                SampleResult(
                    id=sample.id,
                    category=sample.category,
                    source_text=sample.source_text,
                    reference_fa=norm_ref,
                    hypothesis_fa=norm_hyp,
                    chrf=sent_chrf,
                    refused=refused,
                    latency_ms=latency_ms,
                    judge_score=judge_score,
                )
            )

    corpus_chrf, backend = compute_corpus_chrf(hyps, refs)
    n = len(sample_results)
    mean_sample_chrf = round(sum(r.chrf for r in sample_results) / n, 4) if n else 0.0
    refusal_rate = round(sum(1 for r in sample_results if r.refused) / n, 4) if n else 0.0
    avg_latency = round(sum(latencies) / n, 2) if n else 0.0
    sorted_lat = sorted(latencies)
    p95_idx = min(n - 1, int(0.95 * n)) if n else 0
    p95_latency = float(sorted_lat[p95_idx]) if n else 0.0

    # Per-category corpus chrF
    category_chrf: dict[str, float] = {}
    categories = sorted({s.category for s in samples})
    for cat in categories:
        cat_hyps = [r.hypothesis_fa for r in sample_results if r.category == cat]
        cat_refs = [r.reference_fa for r in sample_results if r.category == cat]
        cat_score, _ = compute_corpus_chrf(cat_hyps, cat_refs)
        category_chrf[cat] = cat_score

    avg_judge = round(sum(judge_scores) / len(judge_scores), 3) if judge_scores else None

    return ModelEvalReport(
        model=model,
        num_samples=n,
        corpus_chrf=corpus_chrf,
        mean_sample_chrf=mean_sample_chrf,
        chrf_backend=backend,
        refusal_rate=refusal_rate,
        avg_latency_ms=avg_latency,
        p95_latency_ms=p95_latency,
        avg_judge_score=avg_judge,
        category_chrf=category_chrf,
        samples=sample_results,
    )


async def evaluate_models(
    models: Sequence[str],
    samples_path: str | Path = DEFAULT_SAMPLES_PATH,
    *,
    ollama_url: str = "http://127.0.0.1:11434",
    temperature: float = 0.25,
    judge_model: str | None = None,
    translator_fn: TranslatorFn | None = None,
) -> list[ModelEvalReport]:
    """Evaluate multiple models sequentially over the same benchmark."""
    samples = load_eval_samples(samples_path)
    reports: list[ModelEvalReport] = []
    for model in models:
        reports.append(
            await evaluate_model(
                model,
                samples,
                ollama_url=ollama_url,
                temperature=temperature,
                judge_model=judge_model,
                translator_fn=translator_fn,
            )
        )
    return reports


def format_summary_table(reports: Sequence[ModelEvalReport]) -> str:
    """Format human-readable comparison table across evaluated models."""
    lines = [
        "Model | Samples | chrF | Refusal% | Avg(ms) | Colloquial | Idioms | Literary | Technical | Judge",
        "-" * 98,
    ]
    for rep in reports:
        cat = rep.category_chrf
        judge = f"{rep.avg_judge_score:.2f}" if rep.avg_judge_score is not None else "-"
        lines.append(
            f"{rep.model} | {rep.num_samples} | {rep.corpus_chrf:.2f} | "
            f"{rep.refusal_rate * 100:.1f}% | {rep.avg_latency_ms:.0f} | "
            f"{cat.get('colloquial', 0.0):.2f} | {cat.get('idioms', 0.0):.2f} | "
            f"{cat.get('literary', 0.0):.2f} | {cat.get('technical', 0.0):.2f} | {judge}"
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate EN->FA translation quality across Ollama models.")
    parser.add_argument("--samples", default=str(DEFAULT_SAMPLES_PATH), help="Path to eval_samples.jsonl.")
    parser.add_argument("--models", nargs="+", required=True, help="One or more Ollama model tags to evaluate.")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434", help="Ollama server base URL.")
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--judge-model", default=None, help="Optional Ollama model for LLM-as-a-judge scoring.")
    parser.add_argument("--output", default=None, help="Optional path to save full JSON report.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    reports = asyncio.run(
        evaluate_models(
            args.models,
            samples_path=args.samples,
            ollama_url=args.ollama_url,
            temperature=args.temperature,
            judge_model=args.judge_model,
        )
    )
    print(format_summary_table(reports))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps([r.to_dict() for r in reports], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
