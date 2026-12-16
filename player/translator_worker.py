"""Background asyncio/Qt translation worker with lookahead buffer and pre-translation."""

from __future__ import annotations

import asyncio
import bisect
import logging
import threading
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, Signal

from translator_core.engine import TranslationEngine
from translator_core.models import (
    LineExplanation,
    Register,
    TranslationRequest,
    TranslationResult,
)
from translator_core.subtitles import (
    SubtitleCue,
    extract_embedded_subtitle,
    probe_embedded_subtitles,
    save_subtitle_file,
)

logger = logging.getLogger(__name__)


def find_cue_at_timestamp(
    cues: list[SubtitleCue], position_ms: int
) -> Optional[SubtitleCue]:
    """Return the active SubtitleCue at position_ms, or None if between cues."""
    if not cues:
        return None

    starts = [c.start_ms for c in cues]
    idx = bisect.bisect_right(starts, position_ms) - 1
    if idx < 0:
        return None

    # Check backward in case overlapping cues start earlier and still cover position_ms
    for i in range(idx, max(-1, idx - 5), -1):
        cue = cues[i]
        if cue.start_ms <= position_ms <= cue.end_ms:
            return cue
    return None


def select_lookahead_cues(
    cues: list[SubtitleCue],
    position_ms: int,
    window_size: int = 18,
) -> list[SubtitleCue]:
    """Select up to `window_size` untranslated cues starting at/after position_ms.

    This guarantees seek operations immediately prioritize the upcoming cues at the
    new playback timestamp rather than continuing earlier cues.
    """
    if not cues or window_size <= 0:
        return []

    starts = [c.start_ms for c in cues]
    idx = bisect.bisect_right(starts, position_ms) - 1
    start_pos = max(0, idx)
    # If the cue at idx already ended before position_ms, advance to the next cue
    if start_pos < len(cues) and cues[start_pos].end_ms < position_ms:
        start_pos += 1

    selected: list[SubtitleCue] = []
    for cue in cues[start_pos:]:
        if not (cue.translated_text or "").strip() and cue.text.strip():
            selected.append(cue)
            if len(selected) >= window_size:
                break
    return selected


def build_context_before(
    cues: list[SubtitleCue], cue_index: int, window: int = 4
) -> list[str]:
    """Collect up to `window` preceding English lines for translation context."""
    pos = next((i for i, c in enumerate(cues) if c.index == cue_index), -1)
    if pos <= 0:
        return []
    start = max(0, pos - window)
    return [c.text.strip() for c in cues[start:pos] if c.text.strip()]


def export_subtitles_srt(
    cues: list[SubtitleCue], output_path: str | Path, bilingual: bool = False
) -> Path:
    """Export cues to an RTL-safe .fa.srt (or bilingual) subtitle file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_subtitle_file(cues, str(out), bilingual=bilingual)
    return out


class TranslatorWorker(QObject):
    """Coordinates live lookahead translation, full pre-translate, and MKV probing."""

    cues_translated = Signal(object)  # {cue_index: translated_text}
    pretranslate_progress = Signal(int, int)  # (done_count, total_count)
    pretranslate_state_changed = Signal(str)  # "idle" | "running" | "paused" | "completed" | "cancelled"
    line_explained = Signal(int, object)  # (cue_index, LineExplanation)
    line_retranslated = Signal(int, object)  # (cue_index, TranslationResult)
    models_listed = Signal(object)  # list[str]
    embedded_tracks_probed = Signal(str, object)  # (video_path, tracks)
    embedded_track_extracted = Signal(str)  # extracted_srt_path
    worker_error = Signal(str)

    def __init__(
        self,
        engine: TranslationEngine,
        lookahead_window: int = 18,
        batch_chunk_size: int = 6,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._lookahead_window = max(5, lookahead_window)
        self._batch_chunk_size = max(1, batch_chunk_size)

        self._cues: list[SubtitleCue] = []
        self._project_id: str = "default"
        self._position_ms: int = 0
        self._seek_generation: int = 0
        self._in_flight_indices: set[int] = set()
        self._lock = threading.Lock()

        # Pre-translate state
        self._pretranslate_active: bool = False
        self._pretranslate_paused: bool = False
        self._pretranslate_cancelled: bool = False

        # Dedicated asyncio background thread
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._wake_event: Optional[asyncio.Event] = None
        self._stop_requested: bool = False
        self._ready_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run_loop_thread, name="PlayerTranslatorLoop", daemon=True
        )
        self._thread.start()
        self._ready_event.wait(timeout=5.0)

    def _run_loop_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._wake_event = asyncio.Event()
        self._ready_event.set()
        try:
            loop.run_until_complete(self._worker_main())
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    def _wake(self) -> None:
        if self._loop and self._wake_event and not self._stop_requested:
            try:
                self._loop.call_soon_threadsafe(self._wake_event.set)
            except RuntimeError:
                pass

    def set_subtitles(
        self, cues: list[SubtitleCue], project_id: str, initial_position_ms: int = 0
    ) -> None:
        with self._lock:
            self._cues = list(cues)
            self._project_id = project_id or "default"
            self._position_ms = max(0, int(initial_position_ms))
            self._seek_generation += 1
            self._in_flight_indices.clear()
            self._pretranslate_active = False
            self._pretranslate_paused = False
            self._pretranslate_cancelled = False
        self._wake()

    def notify_position(self, position_ms: int, is_seek: bool = False) -> None:
        with self._lock:
            self._position_ms = max(0, int(position_ms))
            if is_seek:
                self._seek_generation += 1
        self._wake()

    def update_cue_translation(self, cue_index: int, translated_text: str) -> None:
        with self._lock:
            for cue in self._cues:
                if cue.index == cue_index:
                    cue.translated_text = translated_text
                    break

    def start_pretranslate(self) -> None:
        with self._lock:
            if not self._cues:
                return
            self._pretranslate_active = True
            self._pretranslate_paused = False
            self._pretranslate_cancelled = False
        self.pretranslate_state_changed.emit("running")
        self._wake()

    def pause_pretranslate(self) -> None:
        with self._lock:
            if self._pretranslate_active:
                self._pretranslate_paused = True
        self.pretranslate_state_changed.emit("paused")

    def resume_pretranslate(self) -> None:
        with self._lock:
            if self._pretranslate_active:
                self._pretranslate_paused = False
        self.pretranslate_state_changed.emit("running")
        self._wake()

    def cancel_pretranslate(self) -> None:
        with self._lock:
            self._pretranslate_active = False
            self._pretranslate_paused = False
            self._pretranslate_cancelled = True
        self.pretranslate_state_changed.emit("cancelled")

    def request_explain(
        self, cue: SubtitleCue, context_before: list[str], project_id: str
    ) -> None:
        if self._loop and not self._stop_requested:
            asyncio.run_coroutine_threadsafe(
                self._do_explain(cue, context_before, project_id), self._loop
            )

    def request_retranslate(
        self,
        cue: SubtitleCue,
        context_before: list[str],
        project_id: str,
        model_override: Optional[str],
        register: Optional[Register],
    ) -> None:
        if self._loop and not self._stop_requested:
            asyncio.run_coroutine_threadsafe(
                self._do_retranslate(cue, context_before, project_id, model_override, register),
                self._loop,
            )

    def request_models(self) -> None:
        if self._loop and not self._stop_requested:
            asyncio.run_coroutine_threadsafe(self._do_list_models(), self._loop)

    def request_probe_embedded(self, video_path: str) -> None:
        if self._loop and not self._stop_requested:
            asyncio.run_coroutine_threadsafe(
                self._do_probe_embedded(video_path), self._loop
            )

    def request_extract_embedded(
        self, video_path: str, track_index: int, output_path: str
    ) -> None:
        if self._loop and not self._stop_requested:
            asyncio.run_coroutine_threadsafe(
                self._do_extract_embedded(video_path, track_index, output_path),
                self._loop,
            )

    async def _worker_main(self) -> None:
        assert self._wake_event is not None
        while not self._stop_requested:
            did_work = False

            # 1) Prioritize live lookahead around current playback/seek timestamp
            did_work = await self._step_lookahead()

            # 2) If lookahead is satisfied and pre-translate is running, advance batch
            if not did_work:
                did_work = await self._step_pretranslate()

            if not did_work and not self._stop_requested:
                self._wake_event.clear()
                try:
                    await asyncio.wait_for(self._wake_event.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass

    async def _step_lookahead(self) -> bool:
        with self._lock:
            cues_snapshot = list(self._cues)
            pos_ms = self._position_ms
            project_id = self._project_id
            seek_gen = self._seek_generation

        candidates = [
            c
            for c in select_lookahead_cues(
                cues_snapshot, pos_ms, window_size=self._lookahead_window
            )
            if c.index not in self._in_flight_indices
        ]
        if not candidates:
            return False

        chunk = candidates[: self._batch_chunk_size]
        chunk_indices = [c.index for c in chunk]
        with self._lock:
            self._in_flight_indices.update(chunk_indices)

        try:
            ctx = build_context_before(cues_snapshot, chunk[0].index, window=4)
            results = await self._engine.translate_subtitle_batch(
                cues=[(c.index, c.text) for c in chunk],
                project_id=project_id,
                context_before=ctx,
            )
            translated_map: dict[int, str] = {}
            with self._lock:
                for idx, res in results.items():
                    translated_map[idx] = res.translated_text
                for cue in self._cues:
                    if cue.index in translated_map:
                        cue.translated_text = translated_map[cue.index]

            if translated_map:
                self.cues_translated.emit(translated_map)

            # Check if a seek happened while translating; if so, loop immediately picks new pos
            with self._lock:
                if seek_gen != self._seek_generation:
                    logger.debug("Seek detected during lookahead; re-prioritizing immediately.")
            return True
        except Exception as exc:
            logger.warning("Lookahead translation failed: %s", exc)
            self.worker_error.emit(f"Lookahead translation error: {exc}")
            await asyncio.sleep(0.5)
            return False
        finally:
            with self._lock:
                self._in_flight_indices.difference_update(chunk_indices)

    async def _step_pretranslate(self) -> bool:
        with self._lock:
            if (
                not self._pretranslate_active
                or self._pretranslate_paused
                or self._pretranslate_cancelled
            ):
                return False
            cues_snapshot = list(self._cues)
            project_id = self._project_id

        total = len([c for c in cues_snapshot if c.text.strip()])
        if total == 0:
            with self._lock:
                self._pretranslate_active = False
            self.pretranslate_state_changed.emit("completed")
            return False

        remaining = [
            c
            for c in cues_snapshot
            if c.text.strip()
            and not (c.translated_text or "").strip()
            and c.index not in self._in_flight_indices
        ]
        done = total - len(remaining)
        self.pretranslate_progress.emit(done, total)

        if not remaining:
            with self._lock:
                self._pretranslate_active = False
            self.pretranslate_progress.emit(total, total)
            self.pretranslate_state_changed.emit("completed")
            return False

        chunk = remaining[: self._batch_chunk_size]
        chunk_indices = [c.index for c in chunk]
        with self._lock:
            self._in_flight_indices.update(chunk_indices)

        try:
            ctx = build_context_before(cues_snapshot, chunk[0].index, window=4)
            results = await self._engine.translate_subtitle_batch(
                cues=[(c.index, c.text) for c in chunk],
                project_id=project_id,
                context_before=ctx,
            )
            translated_map = {idx: res.translated_text for idx, res in results.items()}
            with self._lock:
                for cue in self._cues:
                    if cue.index in translated_map:
                        cue.translated_text = translated_map[cue.index]
                new_done = sum(
                    1 for c in self._cues if c.text.strip() and (c.translated_text or "").strip()
                )
            if translated_map:
                self.cues_translated.emit(translated_map)
            self.pretranslate_progress.emit(new_done, total)
            return True
        except Exception as exc:
            logger.warning("Pre-translate batch failed: %s", exc)
            self.worker_error.emit(f"Pre-translate error: {exc}")
            with self._lock:
                self._pretranslate_paused = True
            self.pretranslate_state_changed.emit("paused")
            return False
        finally:
            with self._lock:
                self._in_flight_indices.difference_update(chunk_indices)

    async def _do_explain(
        self, cue: SubtitleCue, context_before: list[str], project_id: str
    ) -> None:
        try:
            explanation: LineExplanation = await self._engine.explain_line(
                text=cue.text,
                context_before=context_before,
                project_id=project_id,
            )
            self.line_explained.emit(cue.index, explanation)
        except Exception as exc:
            self.worker_error.emit(f"Line explanation failed: {exc}")

    async def _do_retranslate(
        self,
        cue: SubtitleCue,
        context_before: list[str],
        project_id: str,
        model_override: Optional[str],
        register: Optional[Register],
    ) -> None:
        try:
            req = TranslationRequest(
                text=cue.text,
                project_id=project_id,
                domain="subtitle",
                context_before=context_before,
                register=register,
                force_refresh=True,
                model_override=model_override or None,
            )
            result: TranslationResult = await self._engine.translate(req)
            self.update_cue_translation(cue.index, result.translated_text)
            self.line_retranslated.emit(cue.index, result)
            self.cues_translated.emit({cue.index: result.translated_text})
        except Exception as exc:
            self.worker_error.emit(f"Re-translate failed: {exc}")

    async def _do_list_models(self) -> None:
        try:
            models = await self._engine.list_ollama_models()
            self.models_listed.emit(models)
        except Exception as exc:
            logger.debug("Could not fetch Ollama models: %s", exc)
            self.models_listed.emit([])

    async def _do_probe_embedded(self, video_path: str) -> None:
        try:
            tracks = await asyncio.to_thread(probe_embedded_subtitles, video_path)
            self.embedded_tracks_probed.emit(video_path, tracks)
        except Exception as exc:
            self.worker_error.emit(f"Subtitle probe failed: {exc}")

    async def _do_extract_embedded(
        self, video_path: str, track_index: int, output_path: str
    ) -> None:
        try:
            extracted = await asyncio.to_thread(
                extract_embedded_subtitle, video_path, track_index, output_path
            )
            self.embedded_track_extracted.emit(str(extracted))
        except Exception as exc:
            self.worker_error.emit(f"Subtitle extraction failed: {exc}")

    def shutdown(self) -> None:
        self._stop_requested = True
        if self._loop and self._wake_event:
            try:
                self._loop.call_soon_threadsafe(self._wake_event.set)
            except RuntimeError:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
