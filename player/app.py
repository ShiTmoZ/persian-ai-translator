"""Entry point for the minimalist EN->FA desktop movie player."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import QApplication

from player.main_window import MainWindow


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SedaCinema AI EN->FA Movie Player")
    parser.add_argument("media", nargs="?", help="Optional video file to open on launch")
    parser.add_argument("--subtitle", "-s", default=None, help="Optional subtitle file")
    parser.add_argument("--config", default="data/config.json", help="Path to translation config")
    parser.add_argument(
        "--mock-mpv",
        action="store_true",
        help="Force demo playback mode without loading libmpv-2.dll",
    )
    args = parser.parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("SedaCinema")

    window = MainWindow(config_path=args.config, force_mock_mpv=args.mock_mpv)
    window.show()

    if args.media and Path(args.media).exists():
        window.load_video(args.media)
    if args.subtitle and Path(args.subtitle).exists():
        window.load_subtitle(args.subtitle)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
