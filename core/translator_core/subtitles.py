"""Subtitle loading, RTL-safe SRT/ASS export, and FFmpeg/FFprobe MKV extraction."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import pysubs2
from pydantic import BaseModel

_PERSIAN_RE = re.compile(r"[\u0600-\u06FF]")
_RLE = "\u202B"
_PDF = "\u202C"
_RTL_PREFIXES = ("\u200F", "\u202B", "\u2067")


class SubtitleCue(BaseModel):
    """Single timed subtitle entry."""

    index: int
    start_ms: int
    end_ms: int
    text: str
    translated_text: str = ""


def ensure_rtl_text(text: str) -> str:
    """Wrap Persian lines with Unicode RLE/PDF markers for consistent RTL rendering."""
    if not text:
        return ""
    lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            lines.append("")
            continue
        if _PERSIAN_RE.search(stripped) and not stripped.startswith(_RTL_PREFIXES):
            lines.append(f"{_RLE}{stripped}{_PDF}")
        else:
            lines.append(stripped)
    return "\n".join(lines)


def load_subtitle_file(path: str | Path) -> list[SubtitleCue]:
    """Load an SRT, ASS, SSA, or VTT subtitle file into SubtitleCue objects."""
    sub_path = Path(path)
    if not sub_path.exists():
        raise FileNotFoundError(f"Subtitle file not found: {sub_path}")

    subs: pysubs2.SSAFile | None = None
    last_err: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1256", "latin-1"):
        try:
            subs = pysubs2.load(str(sub_path), encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_err = exc

    if subs is None:
        raise ValueError(f"Unable to decode subtitle file {sub_path}: {last_err}")

    cues: list[SubtitleCue] = []
    for event in subs:
        if getattr(event, "is_comment", False):
            continue
        plain = (event.plaintext or "").strip()
        if not plain:
            continue
        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start_ms=max(0, int(event.start)),
                end_ms=max(0, int(event.end)),
                text=plain,
                translated_text="",
            )
        )
    return cues


def save_subtitle_file(
    cues: list[SubtitleCue],
    path: str | Path,
    bilingual: bool = False,
) -> None:
    """Save SubtitleCue list to SRT/ASS/VTT with RTL-safe Persian formatting."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    subs = pysubs2.SSAFile()
    for cue in cues:
        en_text = cue.text.strip()
        fa_text = ensure_rtl_text(cue.translated_text.strip()) if cue.translated_text.strip() else ""
        if bilingual and fa_text and en_text:
            body = f"{en_text}\n{fa_text}"
        elif fa_text:
            body = fa_text
        else:
            body = en_text

        event = pysubs2.SSAEvent(
            start=max(0, int(cue.start_ms)),
            end=max(0, int(cue.end_ms)),
            text=body.replace("\n", "\\N"),
        )
        subs.append(event)

    subs.save(str(out_path), encoding="utf-8")


def probe_embedded_subtitles(video_path: str | Path) -> list[dict[str, Any]]:
    """Inspect embedded subtitle streams in a video container via ffprobe."""
    vid = Path(video_path)
    if not vid.exists():
        raise FileNotFoundError(f"Video file not found: {vid}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-select_streams",
        "s",
        str(vid),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError("ffprobe was not found on PATH; cannot inspect embedded subtitles.") from exc

    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({proc.returncode}): {proc.stderr.strip()}")

    payload = json.loads(proc.stdout or "{}")
    tracks: list[dict[str, Any]] = []
    for sub_idx, stream in enumerate(payload.get("streams", [])):
        tags = stream.get("tags") or {}
        tracks.append(
            {
                "track_index": int(stream.get("index", sub_idx)),
                "subtitle_index": sub_idx,
                "codec": str(stream.get("codec_name", "")),
                "language": str(tags.get("language", "und")),
                "title": str(tags.get("title", "")),
            }
        )
    return tracks


def extract_embedded_subtitle(
    video_path: str | Path,
    track_index: int,
    output_path: str | Path,
) -> Path:
    """Extract an embedded subtitle stream by ffprobe stream index using ffmpeg."""
    vid = Path(video_path)
    if not vid.exists():
        raise FileNotFoundError(f"Video file not found: {vid}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(vid),
        "-map",
        f"0:{int(track_index)}",
        str(out),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg was not found on PATH; cannot extract embedded subtitles.") from exc

    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()}")
    return out
