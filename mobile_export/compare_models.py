"""Structural and numerical model comparator for BioVanta Heart model.json v2 artifacts.

Validates schema structure, feature order, preprocessing statistics, categories,
and coefficient lengths BEFORE computing numerical tolerances, so truncated
arrays or swapped feature names fail immediately instead of being masked by ``zip``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from heart_risk.engine import HeartRiskEngine  # noqa: E402


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _load_heart_rows_csv(csv_path: Path) -> list[dict[str, float | None]]:
    rows: list[dict[str, float | None]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            row: dict[str, float | None] = {}
            for k, v in raw.items():
                if k == "target":
                    continue
                row[k] = None if (v is None or v.strip() == "") else float(v)
            rows.append(row)
    return rows


def compare_model_specs(
    ref: dict[str, Any],
    cur: dict[str, Any],
    *,
    coef_tol: float = 1e-5,
    stat_tol: float = 1e-12,
    prob_tol: float = 1e-5,
    heart_csv: Path | None = None,
) -> dict[str, Any]:
    """Verify structural identity and numerical closeness of two model.json v2 specs."""
    if not isinstance(ref, dict) or not isinstance(cur, dict):
        raise ValueError("Both model specs must be JSON objects.")

    for top_key in (
        "schema_version",
        "format",
        "default_mode",
        "positive_class",
        "positive_class_label",
    ):
        if ref.get(top_key) != cur.get(top_key):
            raise ValueError(
                f"Top-level contract mismatch on '{top_key}': ref={ref.get(top_key)!r}, cur={cur.get(top_key)!r}."
            )

    ref_bands = ref.get("risk_bands")
    cur_bands = cur.get("risk_bands")
    if not isinstance(ref_bands, dict) or not isinstance(cur_bands, dict):
        raise ValueError("Both model specs must include dict 'risk_bands'.")
    for bkey in ("low_max", "moderate_max"):
        rv = ref_bands.get(bkey)
        cv = cur_bands.get(bkey)
        if not (_is_real_number(rv) and _is_real_number(cv)):
            raise ValueError(f"risk_bands.{bkey} must be finite numbers.")
        if abs(float(rv) - float(cv)) > stat_tol:
            raise ValueError(f"risk_bands.{bkey} mismatch: ref={rv!r}, cur={cv!r}.")

    ref_models = ref.get("models")
    cur_models = cur.get("models")
    if not isinstance(ref_models, dict) or not isinstance(cur_models, dict):
        raise ValueError("Both model specs must include dict 'models'.")
    if set(ref_models.keys()) != set(cur_models.keys()) or set(ref_models.keys()) != {
        "full_13",
        "non_invasive_11",
    }:
        raise ValueError(
            f"Mode keys mismatch: ref={sorted(ref_models.keys())}, cur={sorted(cur_models.keys())}."
        )

    mode_reports: dict[str, Any] = {}
    max_coef_diff_all = 0.0
    max_intercept_diff_all = 0.0

    for mode in ("full_13", "non_invasive_11"):
        rm = ref_models[mode]
        cm = cur_models[mode]
        if not isinstance(rm, dict) or not isinstance(cm, dict):
            raise ValueError(f"{mode}: mode entry must be a dict.")

        for list_key in ("numeric_cols", "categorical_cols", "output_features"):
            if rm.get(list_key) != cm.get(list_key):
                raise ValueError(
                    f"{mode}.{list_key} mismatch or reordering detected: "
                    f"ref={rm.get(list_key)!r} != cur={cm.get(list_key)!r}."
                )

        out_feats = rm["output_features"]
        ref_coef = rm.get("coef")
        cur_coef = cm.get("coef")
        if not isinstance(ref_coef, list) or not isinstance(cur_coef, list):
            raise ValueError(f"{mode}.coef must be a list.")
        if len(ref_coef) != len(out_feats):
            raise ValueError(
                f"{mode} reference coef length ({len(ref_coef)}) != output_features ({len(out_feats)})."
            )
        if len(cur_coef) != len(ref_coef):
            raise ValueError(
                f"{mode} current coef length ({len(cur_coef)}) != reference ({len(ref_coef)}); possible truncation."
            )

        # Numeric preprocessing statistics
        ref_num = rm.get("numeric") or {}
        cur_num = cm.get("numeric") or {}
        if list(ref_num.keys()) != list(cur_num.keys()) or set(ref_num.keys()) != set(rm["numeric_cols"]):
            raise ValueError(f"{mode}.numeric keys mismatch.")
        max_stat_diff = 0.0
        for col in rm["numeric_cols"]:
            rs = ref_num[col]
            cs = cur_num[col]
            for skey in ("median", "mean", "scale"):
                rv = rs.get(skey)
                cv = cs.get(skey)
                if not (_is_real_number(rv) and _is_real_number(cv)):
                    raise ValueError(f"{mode}.numeric.{col}.{skey} non-finite.")
                diff = abs(float(rv) - float(cv))
                max_stat_diff = max(max_stat_diff, diff)
                if diff > stat_tol:
                    raise ValueError(
                        f"{mode}.numeric.{col}.{skey} diff {diff:.3e} exceeds stat_tol {stat_tol:.3e}."
                    )

        # Categorical preprocessing statistics & exact category lists
        ref_cat = rm.get("categorical") or {}
        cur_cat = cm.get("categorical") or {}
        if list(ref_cat.keys()) != list(cur_cat.keys()) or set(ref_cat.keys()) != set(rm["categorical_cols"]):
            raise ValueError(f"{mode}.categorical keys mismatch.")
        for col in rm["categorical_cols"]:
            rs = ref_cat[col]
            cs = cur_cat[col]
            if not (_is_real_number(rs.get("mode")) and _is_real_number(cs.get("mode"))):
                raise ValueError(f"{mode}.categorical.{col}.mode non-finite.")
            if float(rs["mode"]) != float(cs["mode"]):
                raise ValueError(
                    f"{mode}.categorical.{col}.mode mismatch: ref={rs['mode']!r}, cur={cs['mode']!r}."
                )
            rcats = [float(x) for x in rs.get("categories", [])]
            ccats = [float(x) for x in cs.get("categories", [])]
            if rcats != ccats:
                raise ValueError(
                    f"{mode}.categorical.{col}.categories mismatch: ref={rcats!r}, cur={ccats!r}."
                )

        # Numerical weights & intercept checks (strictly after structural parity passes)
        if not all(_is_real_number(w) for w in ref_coef) or not all(_is_real_number(w) for w in cur_coef):
            raise ValueError(f"{mode}.coef contains non-finite value.")
        ri = rm.get("intercept")
        ci = cm.get("intercept")
        if not (_is_real_number(ri) and _is_real_number(ci)):
            raise ValueError(f"{mode}.intercept contains non-finite value.")

        max_coef_diff = max(abs(float(a) - float(b)) for a, b in zip(ref_coef, cur_coef))
        max_int_diff = abs(float(ri) - float(ci))
        max_coef_diff_all = max(max_coef_diff_all, max_coef_diff)
        max_intercept_diff_all = max(max_intercept_diff_all, max_int_diff)

        if max_coef_diff >= coef_tol:
            raise ValueError(
                f"{mode}: max |coef_ref - coef_cur| = {max_coef_diff:.3e} >= coef_tol ({coef_tol:.3e})."
            )
        if max_int_diff >= coef_tol:
            raise ValueError(
                f"{mode}: |intercept_ref - intercept_cur| = {max_int_diff:.3e} >= coef_tol ({coef_tol:.3e})."
            )

        mode_reports[mode] = {
            "n_output_features": len(out_feats),
            "max_stat_diff": max_stat_diff,
            "max_coef_diff": max_coef_diff,
            "max_intercept_diff": max_int_diff,
        }

    if heart_csv is not None:
        rows = _load_heart_rows_csv(heart_csv)
        ref_eng = HeartRiskEngine(ref)
        cur_eng = HeartRiskEngine(cur)
        for mode in ("full_13", "non_invasive_11"):
            max_prob_diff = 0.0
            class_mismatches = 0
            band_mismatches = 0
            for r in rows:
                p_ref = ref_eng.predict_research(r, mode=mode)
                p_cur = cur_eng.predict_research(r, mode=mode)
                max_prob_diff = max(max_prob_diff, abs(p_ref.probability - p_cur.probability))
                if (p_ref.probability >= 0.5) != (p_cur.probability >= 0.5):
                    class_mismatches += 1
                if p_ref.risk_band != p_cur.risk_band:
                    band_mismatches += 1
            mode_reports[mode]["n_rows_compared"] = len(rows)
            mode_reports[mode]["max_prob_diff"] = max_prob_diff
            mode_reports[mode]["class_mismatches_at_0_5"] = class_mismatches
            mode_reports[mode]["band_mismatches"] = band_mismatches
            if max_prob_diff >= prob_tol:
                raise ValueError(
                    f"{mode}: max |prob_ref - prob_cur| = {max_prob_diff:.3e} >= prob_tol ({prob_tol:.3e})."
                )
            if class_mismatches > 0 or band_mismatches > 0:
                raise ValueError(
                    f"{mode}: classification/band drift across {len(rows)} rows "
                    f"(class_mismatches={class_mismatches}, band_mismatches={band_mismatches})."
                )

    return {
        "max_coef_diff": max_coef_diff_all,
        "max_intercept_diff": max_intercept_diff_all,
        "modes": mode_reports,
    }


def _load_json_from_git(git_spec: str) -> dict[str, Any]:
    raw = subprocess.check_output(["git", "show", git_spec], cwd=ROOT, text=True)
    return json.loads(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Structural + numerical comparator for model.json v2.")
    parser.add_argument("paths", nargs="+", help="<ref.json> <cur.json> or single <cur.json> with --ref-git")
    parser.add_argument("--ref-git", help="Load reference JSON from git revision (e.g. HEAD:mobile_export/model.json).")
    parser.add_argument("--coef-tol", type=float, default=1e-5, help="Maximum allowed coefficient/intercept diff.")
    parser.add_argument("--stat-tol", type=float, default=1e-12, help="Maximum allowed median/mean/scale diff.")
    parser.add_argument("--prob-tol", type=float, default=1e-5, help="Maximum allowed prediction prob diff across CSV rows.")
    parser.add_argument("--heart-csv", type=Path, default=None, help="Optional heart.csv path to check end-to-end probs & classes.")
    args = parser.parse_args(argv)

    if args.ref_git:
        if len(args.paths) != 1:
            parser.error("Provide exactly one <cur.json> path when using --ref-git.")
        ref_spec = _load_json_from_git(args.ref_git)
        cur_spec = json.loads(Path(args.paths[0]).read_text(encoding="utf-8"))
    else:
        if len(args.paths) != 2:
            parser.error("Provide two paths: <ref.json> <cur.json> (or pass --ref-git).")
        ref_spec = json.loads(Path(args.paths[0]).read_text(encoding="utf-8"))
        cur_spec = json.loads(Path(args.paths[1]).read_text(encoding="utf-8"))

    heart_csv = args.heart_csv.resolve() if args.heart_csv else None
    report = compare_model_specs(
        ref_spec,
        cur_spec,
        coef_tol=args.coef_tol,
        stat_tol=args.stat_tol,
        prob_tol=args.prob_tol,
        heart_csv=heart_csv,
    )
    for mode, mr in report["modes"].items():
        extra = ""
        if "n_rows_compared" in mr:
            extra = (
                f", max_prob_diff={mr['max_prob_diff']:.3e}, "
                f"rows={mr['n_rows_compared']}, class_flips={mr['class_mismatches_at_0_5']}"
            )
        print(
            f"OK [{mode}]: dims={mr['n_output_features']}, "
            f"stat_diff={mr['max_stat_diff']:.3e}, coef_diff={mr['max_coef_diff']:.3e}, "
            f"intercept_diff={mr['max_intercept_diff']:.3e}{extra}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
