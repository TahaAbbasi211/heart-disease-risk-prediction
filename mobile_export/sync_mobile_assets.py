"""Synchronize or verify byte-identical mobile copies of model artifacts.

Pure Python standard library tool keeping single-source-of-truth parity between:
  - ``mobile_export/model.json`` -> ``android_app/assets/model.json``
  - ``mobile_export/golden_cases.json`` -> ``android_app/test/golden_cases.json``

Usage from repository root:
  python mobile_export/sync_mobile_assets.py           # copy when missing or changed
  python mobile_export/sync_mobile_assets.py --check   # exit 0 if byte-identical, else 1
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
ASSET_PAIRS: tuple[tuple[str, str], ...] = (
    ("mobile_export/model.json", "android_app/assets/model.json"),
    ("mobile_export/golden_cases.json", "android_app/test/golden_cases.json"),
)


def _files_equal(src: Path, dst: Path) -> bool:
    return src.is_file() and dst.is_file() and src.read_bytes() == dst.read_bytes()


def sync_assets(root: Path = DEFAULT_ROOT, *, check_only: bool = False) -> int:
    """Sync mobile assets or strictly verify byte-for-byte identity."""
    out_of_sync: list[str] = []

    for src_rel, dst_rel in ASSET_PAIRS:
        src = root / src_rel
        dst = root / dst_rel
        if not src.is_file():
            print(f"MISSING SOURCE: {src_rel}", file=sys.stderr)
            out_of_sync.append(dst_rel)
            continue

        if _files_equal(src, dst):
            print(f"OK (byte-identical): {src_rel} == {dst_rel}")
            continue

        if check_only:
            status = "MISSING" if not dst.exists() else "OUT OF SYNC"
            print(f"{status}: {dst_rel} differs from {src_rel}", file=sys.stderr)
            out_of_sync.append(dst_rel)
            continue

        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if not _files_equal(src, dst):
            print(f"COPY VERIFICATION FAILED: {dst_rel}", file=sys.stderr)
            out_of_sync.append(dst_rel)
        else:
            print(f"SYNCED: {src_rel} -> {dst_rel}")

    return 1 if out_of_sync else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync or verify mobile_export JSON copies in android_app/."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read-only verification mode; exits non-zero if any copy differs.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Repository root directory containing mobile_export/ and android_app/.",
    )
    args = parser.parse_args(argv)
    return sync_assets(args.root.resolve(), check_only=bool(args.check))


if __name__ == "__main__":
    raise SystemExit(main())
