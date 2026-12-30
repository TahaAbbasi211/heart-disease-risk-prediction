"""Unified repository verification entrypoint for local runs and CI.

Pure Python standard library tool supporting non-mutating fast verification
(default) and full clean-temp-directory reproduction + debug APK build (--full).

Usage from repository root:
  python scripts/verify_project.py
  python scripts/verify_project.py --offline
  python scripts/verify_project.py --full --offline
  python scripts/verify_project.py --skip-flutter
  python scripts/verify_project.py --flutter-bin D:/toolchain/flutter/bin/flutter.bat
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
ANDROID_DIR = ROOT / "android_app"
LOCAL_PROPERTIES = ANDROID_DIR / "android" / "local.properties"

ISOLATION_CODE = (
    "import ast, pathlib, sys; "
    "banned = {'scripts', 'sklearn', 'numpy', 'pandas', 'scipy', 'joblib', 'shap', 'matplotlib', 'seaborn'}; "
    "runtime = [pathlib.Path('app.py'), *sorted(pathlib.Path('heart_risk').glob('*.py'))]; "
    "\nfor p in runtime:\n"
    "    tree = ast.parse(p.read_text(encoding='utf-8'), filename=str(p));\n"
    "    for n in ast.walk(tree):\n"
    "        if isinstance(n, ast.Import):\n"
    "            for a in n.names:\n"
    "                assert a.name.split('.')[0] not in banned, f'{p}: {a.name}'\n"
    "        elif isinstance(n, ast.ImportFrom) and n.module:\n"
    "            assert n.module.split('.')[0] not in banned, f'{p}: {n.module}'\n"
    "import heart_risk; "
    "mods = {m.split('.')[0] for m in sys.modules}; "
    "bad = sorted(mods & banned); "
    "assert not bad, bad; "
    "res = heart_risk.predict(heart_risk.DEFAULT_INPUTS); "
    "print(f'Runtime isolation OK (p={res.probability:.6f}, mode={res.mode})')"
)


@dataclass
class StepResult:
    name: str
    command_str: str
    returncode: int
    duration_s: float
    status: str


def _unescape_java_properties(raw: str) -> str:
    # Handle common Windows path escapes in gradle local.properties (e.g. D\:\\toolchain\\flutter)
    return raw.replace("\\\\", "\\").replace("\\:", ":")


def resolve_flutter_binary(explicit: str | None) -> str | None:
    """Resolve flutter CLI from --flutter-bin, PATH, or android/local.properties."""
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return str(p)
        resolved = shutil.which(explicit)
        if resolved:
            return resolved
        raise FileNotFoundError(f"Specified --flutter-bin not found: {explicit}")

    for candidate in ("flutter.bat", "flutter"):
        found = shutil.which(candidate)
        if found:
            return found

    if LOCAL_PROPERTIES.is_file():
        for line in LOCAL_PROPERTIES.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == "flutter.sdk":
                sdk_dir = Path(_unescape_java_properties(val.strip()))
                for exe_name in ("flutter.bat", "flutter"):
                    cand = sdk_dir / "bin" / exe_name
                    if cand.is_file():
                        return str(cand)
    return None


def _run_step(name: str, cmd: list[str], *, cwd: Path = ROOT) -> StepResult:
    cmd_str = " ".join(cmd)
    print(f"\n==> [{name}] {cmd_str} (cwd={cwd.name})")
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=cwd, text=True, check=False)
    dt = time.monotonic() - t0
    status = "PASS" if proc.returncode == 0 else "FAIL"
    print(f"<== [{name}] {status} (exit={proc.returncode}, {dt:.2f}s)")
    return StepResult(
        name=name,
        command_str=cmd_str,
        returncode=proc.returncode,
        duration_s=dt,
        status=status,
    )


def _print_summary(results: list[StepResult]) -> None:
    print("\n" + "=" * 88)
    print(f"{'Step':<28} {'Status':<8} {'Time(s)':>8} {'Exit':>6}  Command")
    print("-" * 88)
    for r in results:
        cmd_disp = r.command_str if len(r.command_str) <= 44 else r.command_str[:41] + "..."
        print(f"{r.name:<28} {r.status:<8} {r.duration_s:>8.2f} {r.returncode:>6}  {cmd_disp}")
    print("=" * 88)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified BioVanta Heart project verifier (non-mutating by default)."
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also run full evaluation, export, model comparison & debug APK build in clean temp dir.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Require offline execution (pre-cached UCI cohorts & flutter --offline).",
    )
    parser.add_argument(
        "--flutter-bin",
        default=None,
        help="Explicit path to flutter / flutter.bat executable.",
    )
    parser.add_argument(
        "--skip-flutter",
        action="store_true",
        help="Skip Flutter pub get, analyze, test, and APK build steps.",
    )
    args = parser.parse_args(argv)

    py = sys.executable
    results: list[StepResult] = []

    # 1. Fast non-mutating core Python & asset checks
    results.append(_run_step("pip_check", [py, "-m", "pip", "check"]))
    results.append(_run_step("runtime_isolation", [py, "-c", ISOLATION_CODE]))
    results.append(
        _run_step("sync_assets_check", [py, "mobile_export/sync_mobile_assets.py", "--check"])
    )
    results.append(
        _run_step("readme_metrics_check", [py, "scripts/sync_readme_metrics.py", "--check"])
    )
    results.append(_run_step("verify_formula", [py, "mobile_export/verify_formula.py"]))
    results.append(_run_step("pytest_suite", [py, "-m", "pytest", "-q"]))
    results.append(_run_step("git_diff_check", ["git", "diff", "--check"]))

    # 2. Full clean temp-dir reproduction (outside repo; committed files untouched)
    if args.full:
        with tempfile.TemporaryDirectory(prefix="biovanta_repro_") as td:
            tmp_dir = Path(td).resolve()
            if ROOT == tmp_dir or ROOT in tmp_dir.parents:
                raise RuntimeError(f"Temp directory must sit outside repo root: {tmp_dir}")
            tmp_docs = tmp_dir / "docs"
            tmp_export = tmp_dir / "export"
            tmp_sync_repo = tmp_dir / "sync_repo"
            ext_dir = (
                str((ROOT / "data" / "external").resolve())
                if args.offline
                else str((tmp_dir / "external").resolve())
            )

            eval_cmd = [
                py,
                "scripts/evaluate_heart.py",
                "--external-dir",
                ext_dir,
                "--docs-dir",
                str(tmp_docs),
            ]
            if args.offline:
                eval_cmd.append("--offline")
            res_eval = _run_step("repro_evaluate_heart", eval_cmd)
            results.append(res_eval)

            if res_eval.returncode == 0:
                res_exp = _run_step(
                    "repro_export_model",
                    [
                        py,
                        "mobile_export/export_model.py",
                        "--eval-metrics",
                        str(tmp_docs / "evaluation_metrics.json"),
                        "--output-dir",
                        str(tmp_export),
                    ],
                )
                results.append(res_exp)
                if res_exp.returncode == 0:
                    results.append(
                        _run_step(
                            "repro_compare_models",
                            [
                                py,
                                "mobile_export/compare_models.py",
                                "mobile_export/model.json",
                                str(tmp_export / "model.json"),
                                "--heart-csv",
                                "data/heart.csv",
                            ],
                        )
                    )
                    # Verify sync + --check inside isolated temp workspace
                    (tmp_sync_repo / "mobile_export").mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(
                        tmp_export / "model.json",
                        tmp_sync_repo / "mobile_export" / "model.json",
                    )
                    shutil.copyfile(
                        tmp_export / "golden_cases.json",
                        tmp_sync_repo / "mobile_export" / "golden_cases.json",
                    )
                    res_sync = _run_step(
                        "repro_temp_sync",
                        [py, "mobile_export/sync_mobile_assets.py", "--root", str(tmp_sync_repo)],
                    )
                    results.append(res_sync)
                    if res_sync.returncode == 0:
                        results.append(
                            _run_step(
                                "repro_temp_sync_check",
                                [
                                    py,
                                    "mobile_export/sync_mobile_assets.py",
                                    "--check",
                                    "--root",
                                    str(tmp_sync_repo),
                                ],
                            )
                        )

    # 3. Flutter & Android checks
    if not args.skip_flutter:
        flutter_exe = resolve_flutter_binary(args.flutter_bin)
        if flutter_exe is None:
            results.append(
                StepResult(
                    name="flutter_resolve",
                    command_str="flutter (not found in PATH or local.properties)",
                    returncode=1,
                    duration_s=0.0,
                    status="FAIL",
                )
            )
        else:
            pub_cmd = [flutter_exe, "pub", "get"]
            if args.offline:
                pub_cmd.append("--offline")
            results.append(_run_step("flutter_pub_get", pub_cmd, cwd=ANDROID_DIR))
            results.append(
                _run_step("flutter_analyze", [flutter_exe, "analyze", "--no-pub"], cwd=ANDROID_DIR)
            )
            results.append(
                _run_step(
                    "flutter_test",
                    [flutter_exe, "test", "--no-pub", "-r", "expanded"],
                    cwd=ANDROID_DIR,
                )
            )
            if args.full:
                results.append(
                    _run_step(
                        "flutter_build_debug_apk",
                        [flutter_exe, "build", "apk", "--debug", "--no-pub"],
                        cwd=ANDROID_DIR,
                    )
                )

    _print_summary(results)
    failed = [r for r in results if r.returncode != 0]
    if failed:
        print(f"VERIFICATION FAILED ({len(failed)} step(s) failed).", file=sys.stderr)
        return 1
    print(f"VERIFICATION PASSED ({len(results)}/{len(results)} step(s) succeeded).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
