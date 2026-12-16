"""Setup helper to locate or download 64-bit Windows libmpv-2.dll into player/bin/."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

GITHUB_LATEST_RELEASE_API = (
    "https://api.github.com/repos/shinchiro/mpv-winbuild-cmake/releases/latest"
)
RELEASES_PAGE_URL = "https://github.com/shinchiro/mpv-winbuild-cmake/releases"


def get_mpv_bin_dir() -> Path:
    """Return the player/bin directory path where libmpv-2.dll is expected."""
    return Path(__file__).resolve().parent / "bin"


def find_libmpv_dll(bin_dir: Optional[Path] = None) -> Optional[Path]:
    """Locate libmpv-2.dll (or mpv-2.dll) in player/bin or on PATH."""
    target_dir = bin_dir or get_mpv_bin_dir()
    for name in ("libmpv-2.dll", "mpv-2.dll", "libmpv-1.dll"):
        candidate = target_dir / name
        if candidate.is_file():
            return candidate
    for path_entry in os.environ.get("PATH", "").split(os.pathsep):
        if not path_entry:
            continue
        p = Path(path_entry)
        for name in ("libmpv-2.dll", "mpv-2.dll"):
            candidate = p / name
            if candidate.is_file():
                return candidate
    return None


def configure_mpv_dll_directory(bin_dir: Optional[Path] = None) -> Optional[Path]:
    """Register player/bin with os.add_dll_directory and PATH if it exists."""
    target_dir = bin_dir or get_mpv_bin_dir()
    if target_dir.is_dir():
        dir_str = str(target_dir)
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(dir_str)
            except OSError:
                pass
        current_path = os.environ.get("PATH", "")
        if dir_str not in current_path.split(os.pathsep):
            os.environ["PATH"] = dir_str + os.pathsep + current_path
    return find_libmpv_dll(target_dir)


def _find_7z_executable() -> Optional[str]:
    """Find a 7-Zip or bsdtar executable capable of extracting .7z archives."""
    for candidate in ("7z", "7za", "7zr"):
        found = shutil.which(candidate)
        if found:
            return found
    for fixed in (
        r"C:\Program Files\7-Zip\7z.exe",
        r"C:\Program Files (x86)\7-Zip\7z.exe",
    ):
        if Path(fixed).is_file():
            return fixed
    return None


def _extract_dll_from_archive(archive_path: Path, dest_dir: Path) -> Optional[Path]:
    """Extract libmpv-2.dll from a downloaded .7z or .zip archive into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    suffix = archive_path.suffix.lower()

    if suffix == ".zip":
        import zipfile

        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.namelist():
                lower = member.lower()
                if lower.endswith("libmpv-2.dll") or lower.endswith("mpv-2.dll"):
                    out_file = dest_dir / Path(member).name
                    with zf.open(member) as src, open(out_file, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    return out_file
        return None

    if suffix == ".7z":
        # 1) Try py7zr if available in environment
        try:
            import py7zr  # type: ignore

            with tempfile.TemporaryDirectory() as tmp_extract:
                with py7zr.SevenZipFile(archive_path, mode="r") as archive:
                    targets = [
                        n
                        for n in archive.getnames()
                        if n.lower().endswith(("libmpv-2.dll", "mpv-2.dll"))
                    ]
                    if targets:
                        archive.extract(path=tmp_extract, targets=targets)
                        for t in targets:
                            src = Path(tmp_extract) / t
                            if src.is_file():
                                out_file = dest_dir / src.name
                                shutil.copy2(src, out_file)
                                return out_file
        except ImportError:
            pass

        # 2) Try 7z CLI
        seven_zip = _find_7z_executable()
        if seven_zip:
            with tempfile.TemporaryDirectory() as tmp_extract:
                cmd = [
                    seven_zip,
                    "e",
                    str(archive_path),
                    f"-o{tmp_extract}",
                    "libmpv-2.dll",
                    "mpv-2.dll",
                    "-r",
                    "-y",
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode == 0:
                    for name in ("libmpv-2.dll", "mpv-2.dll"):
                        candidate = Path(tmp_extract) / name
                        if candidate.is_file():
                            out_file = dest_dir / name
                            shutil.copy2(candidate, out_file)
                            return out_file

        # 3) Try Windows built-in bsdtar (supports 7z on modern Windows 10/11)
        tar_exe = shutil.which("tar")
        if tar_exe:
            with tempfile.TemporaryDirectory() as tmp_extract:
                proc = subprocess.run(
                    [tar_exe, "-xf", str(archive_path), "-C", tmp_extract],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode == 0:
                    for dll in Path(tmp_extract).rglob("*.dll"):
                        if dll.name.lower() in ("libmpv-2.dll", "mpv-2.dll"):
                            out_file = dest_dir / dll.name
                            shutil.copy2(dll, out_file)
                            return out_file

    return None


def _select_mpv_dev_asset(release_data: dict) -> Optional[tuple[str, str]]:
    """Select the 64-bit Windows mpv-dev-x86_64 asset from GitHub release JSON."""
    assets = release_data.get("assets", [])
    preferred: list[tuple[str, str]] = []
    fallback: list[tuple[str, str]] = []
    for asset in assets:
        name = str(asset.get("name", ""))
        url = str(asset.get("browser_download_url", ""))
        lower = name.lower()
        if not url:
            continue
        if "mpv-dev-x86_64" in lower and "v3" not in lower and lower.endswith((".7z", ".zip")):
            preferred.append((name, url))
        elif "mpv-dev-x86_64" in lower and lower.endswith((".7z", ".zip")):
            fallback.append((name, url))
    if preferred:
        return preferred[0]
    if fallback:
        return fallback[0]
    return None


def download_libmpv(
    bin_dir: Optional[Path] = None,
    direct_url: Optional[str] = None,
    timeout: float = 60.0,
) -> Path:
    """Download 64-bit Windows libmpv-2.dll from shinchiro/mpv-winbuild-cmake into player/bin/."""
    target_dir = bin_dir or get_mpv_bin_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    existing = find_libmpv_dll(target_dir)
    if existing:
        return existing

    asset_name: str
    download_url: str
    if direct_url:
        download_url = direct_url
        asset_name = Path(direct_url.split("?")[0]).name or "mpv-dev-x86_64.7z"
    else:
        req = urllib.request.Request(
            GITHUB_LATEST_RELEASE_API,
            headers={"User-Agent": "translate-player-setup/0.1", "Accept": "application/vnd.github+json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            release_data = json.loads(resp.read().decode("utf-8"))
        selected = _select_mpv_dev_asset(release_data)
        if not selected:
            raise RuntimeError(
                f"Could not find an mpv-dev-x86_64 archive in {RELEASES_PAGE_URL}."
            )
        asset_name, download_url = selected

    print(f"Downloading {asset_name} from {download_url} ...")
    with tempfile.TemporaryDirectory() as tmp_dir:
        archive_path = Path(tmp_dir) / asset_name
        req = urllib.request.Request(
            download_url,
            headers={"User-Agent": "translate-player-setup/0.1"},
        )
        with urllib.request.urlopen(req, timeout=max(timeout, 120.0)) as resp, open(
            archive_path, "wb"
        ) as dst:
            shutil.copyfileobj(resp, dst)

        if archive_path.suffix.lower() == ".dll":
            out = target_dir / "libmpv-2.dll"
            shutil.copy2(archive_path, out)
            return out

        extracted = _extract_dll_from_archive(archive_path, target_dir)
        if not extracted:
            raise RuntimeError(
                f"Downloaded {asset_name}, but failed to extract libmpv-2.dll. "
                "Install 7-Zip or py7zr, or extract libmpv-2.dll manually into "
                f"{target_dir}."
            )
        return extracted


def manual_setup_instructions(bin_dir: Optional[Path] = None) -> str:
    """Return clear manual setup instructions for installing libmpv-2.dll."""
    target_dir = bin_dir or get_mpv_bin_dir()
    return (
        "libmpv-2.dll was not found.\n"
        f"1. Run: python -m player.setup_mpv\n"
        f"2. Or download `mpv-dev-x86_64-*.7z` from {RELEASES_PAGE_URL}\n"
        f"3. Extract `libmpv-2.dll` into: {target_dir}"
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and install 64-bit Windows libmpv-2.dll into player/bin/."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only check whether libmpv-2.dll is already available.",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Optional direct archive or DLL URL to download.",
    )
    parser.add_argument(
        "--bin-dir",
        default=None,
        help="Override target directory (defaults to player/bin).",
    )
    args = parser.parse_args(argv)
    target_dir = Path(args.bin_dir) if args.bin_dir else get_mpv_bin_dir()

    found = find_libmpv_dll(target_dir)
    if found:
        print(f"libmpv ready: {found}")
        return 0
    if args.check:
        print(manual_setup_instructions(target_dir))
        return 1

    try:
        installed = download_libmpv(bin_dir=target_dir, direct_url=args.url)
        print(f"Successfully installed: {installed}")
        return 0
    except (urllib.error.URLError, OSError, RuntimeError) as exc:
        print(f"Automated download failed: {exc}", file=sys.stderr)
        print(manual_setup_instructions(target_dir), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
