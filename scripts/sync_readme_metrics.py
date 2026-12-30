"""Generate and verify machine-derived metric blocks in README.md.

Keeps marked numerical summary sections in ``README.md`` strictly synchronized
with ``docs/evaluation_metrics.json`` while preserving manual prose outside
the markers verbatim.

Markers in README.md:
  - ``<!-- BEGIN:AUTO_METRICS_INTERNAL -->`` ... ``<!-- END:AUTO_METRICS_INTERNAL -->``
  - ``<!-- BEGIN:AUTO_METRICS_EXTERNAL -->`` ... ``<!-- END:AUTO_METRICS_EXTERNAL -->``

Usage:
  python scripts/sync_readme_metrics.py           # update marked blocks
  python scripts/sync_readme_metrics.py --check   # exit 0 if in sync, else 1 with diff
"""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ml_common import write_text_lf  # noqa: E402

DEFAULT_README = ROOT / "README.md"
DEFAULT_METRICS = ROOT / "docs" / "evaluation_metrics.json"

INTERNAL_START = "<!-- BEGIN:AUTO_METRICS_INTERNAL -->"
INTERNAL_END = "<!-- END:AUTO_METRICS_INTERNAL -->"
EXTERNAL_START = "<!-- BEGIN:AUTO_METRICS_EXTERNAL -->"
EXTERNAL_END = "<!-- END:AUTO_METRICS_EXTERNAL -->"


def _f3(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.3f}"


def _f4(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.4f}"


def _pct1(val: float | None) -> str:
    return "N/A" if val is None else f"{val * 100.0:.1f}%"


def _fmt_boot(val: float | None, boot_block: dict[str, Any] | None) -> str:
    if val is None:
        return "N/A"
    if not isinstance(boot_block, dict) or not boot_block.get("ci_95"):
        return f"`{val:.4f}`"
    lo, hi = boot_block["ci_95"]
    return f"`{val:.4f}` (`[{lo:.3f}, {hi:.3f}]`)"


def _fmt_nested_cell(metric_block: dict[str, Any], *, with_range: bool = False) -> str:
    base = f"`{_f3(metric_block.get('mean'))} ± {_f3(metric_block.get('std'))}`"
    if with_range:
        rng = metric_block.get("fold_range_95") or [None, None]
        return f"{base} `[{_f3(rng[0])}, {_f3(rng[1])}]`"
    return base


def _fmt_test61_line(label: str, r: dict[str, Any]) -> str:
    boot = r.get("bootstrap_ci") or {}
    th = r.get("threshold_0_5") or {}
    sens = th.get("sensitivity") or {}
    spec = th.get("specificity") or {}
    ap_val = r.get("average_precision", r.get("pr_auc"))
    return (
        f"- `{label}`: ROC-AUC {_fmt_boot(r.get('roc_auc'), boot.get('roc_auc'))}, "
        f"AP `{_f4(ap_val)}`, "
        f"Brier {_fmt_boot(r.get('brier'), boot.get('brier'))}, "
        f"ECE `{_f4(r.get('ece_10bin'))}`, "
        f"Sensitivity `{sens.get('numerator', 0)}/{sens.get('denominator', 0)}`, "
        f"Specificity `{spec.get('numerator', 0)}/{spec.get('denominator', 0)}`."
    )


def render_internal_metrics_block(metrics: dict[str, Any]) -> str:
    grid = metrics["grid_search_train_242"]
    ncv = metrics["nested_cv_10x5_all_303"]
    t61 = metrics["test_61"]
    ds = metrics["dataset"]
    auto_r = metrics.get("test_61_auto_route")

    c_full = grid["full_13"]["best_c"]
    c_ni = grid["non_invasive_11"]["best_c"]
    n_test = t61["logreg_full_13"]["n"]
    n_test_pos = t61["logreg_full_13"]["n_pos"]

    lines = [
        f"### 1. Primary Internal Benchmark — Nested `10×5` Repeated Stratified CV (`N = {ds['cleveland_n']}`)",
        "",
        f"Final exported weights are fitted strictly on **`X_train` (`N={ds['train_n']}`, `random_state={ds['random_state']}`)** after 5-fold CV hyperparameter selection (`C={c_full}` for `full_13`, `C={c_ni}` for `non_invasive_11`). **Nested `10×5` CV** (inner 5-fold `C` tuning inside each of 50 outer splits across all `N={ds['cleveland_n']}` rows, with in-fold imputation/scaling/encoding) serves as the primary internal generalization benchmark; brackets `[2.5%, 97.5%]` show cross-fold empirical dispersion across 50 overlapping splits (**not** an independent confidence interval):",
        "",
        "| Model (Nested `10×5`, Inner `C` Tuned) | ROC-AUC (Mean ± SD `[50-fold range]`) | AP (`average_precision_score`) | Brier | 10-Bin ECE | Log-Loss |",
        "|---|---|---|---|---|---|",
    ]
    for key, label in (
        ("logreg_full_13", "Logistic Regression (`full_13`)"),
        ("logreg_non_invasive_11", "Logistic Regression (`non_invasive_11`)"),
    ):
        m = ncv[key]
        ap_block = m.get("average_precision", m.get("pr_auc"))
        lines.append(
            f"| {label} | {_fmt_nested_cell(m['roc_auc'], with_range=True)} | "
            f"{_fmt_nested_cell(ap_block)} | {_fmt_nested_cell(m['brier'])} | "
            f"{_fmt_nested_cell(m['ece_10bin'])} | {_fmt_nested_cell(m['log_loss'])} |"
        )

    lines.extend(
        [
            "",
            f"Held-out **`test_{n_test}` (`N = {n_test}`, `{n_test_pos}` positive, evaluated once using `X_train` weights):**",
            _fmt_test61_line("full_13", t61["logreg_full_13"]),
            _fmt_test61_line("non_invasive_11", t61["logreg_non_invasive_11"]),
        ]
    )
    if auto_r:
        rc = auto_r["route_counts"]
        lines.append(
            _fmt_test61_line(
                f"auto route ({rc['full_13']} full_13 / {rc['non_invasive_11']} non_invasive_11)",
                auto_r["evaluation"],
            )
            + " *(routing sanity check only; too few redirected rows for superiority claims)*"
        )
    return "\n".join(lines)


def render_external_metrics_block(metrics: dict[str, Any]) -> str:
    ext = metrics["external_validation"]
    cohorts = ext["cohorts"]
    results = ext["results"]

    lines = [
        "### 2. Zero-Retraining External Evaluation & Pre-Imputation Form Coverage (`non_invasive_11`)",
        "",
        "External hospitals (`data/external/`, identity- and format-validated before label construction via `scripts/data_validation.py`) are reported across three distinct protocols: (1) **Raw** (`? -> NaN`), (2) **Cleaned** (`chol/trestbps == 0 -> NaN`), and (3) **Form-Eligible 11/11** (complete & in-bounds before imputation, `0%` imputation):",
        "",
        "| Cohort | Total N (Prev) | Form-Eligible 11/11 (Pos / Neg) | Cleaned ROC-AUC `[95% Boot CI]` | Cleaned ECE | Eligible 11/11 ROC-AUC | Mean Pred vs Obs (Cleaned) |",
        "|---|---|---|---|---|---|---|",
    ]

    for ckey in ("hungarian", "switzerland", "va", "pooled_external"):
        meta = cohorts[ckey]
        cov = meta["coverage"]
        res_cln = results[ckey]["impossible_zeros_as_nan"]
        res_elig = results[ckey]["form_eligible_11"]
        boot_cln = (res_cln.get("bootstrap_ci") or {}).get("roc_auc")
        boot_elig = (res_elig.get("bootstrap_ci") or {}).get("roc_auc")

        if cov["n_eligible_11"] == 0:
            elig_cov_col = f"`0 / {cov['n_total']}` (`100% chol=0`)"
            elig_auc_col = "`N/A` (empty)"
        else:
            elig_cov_col = (
                f"`{cov['n_eligible_11']} / {cov['n_total']}` "
                f"(`{cov['eligible_n_pos']}+ / {cov['eligible_n_neg']}-`)"
            )
            elig_auc_col = _fmt_boot(res_elig.get("roc_auc"), boot_elig)

        extra_neg = ", `8-`" if ckey == "switzerland" else ""
        lines.append(
            f"| {meta['label']} | `{meta['n']}` (`{_pct1(meta['prevalence'])}`{extra_neg}) | "
            f"{elig_cov_col} | {_fmt_boot(res_cln.get('roc_auc'), boot_cln)} | "
            f"`{_f4(res_cln.get('ece_10bin'))}` | {elig_auc_col} | "
            f"`{_f3(res_cln.get('mean_pred_prob'))}` vs `{_f3(meta.get('prevalence'))}` |"
        )

    pooled_cln_auc = _f4(results["pooled_external"]["impossible_zeros_as_nan"].get("roc_auc"))
    pooled_elig_auc = _f4(results["pooled_external"]["form_eligible_11"].get("roc_auc"))
    swz_elig = cohorts["switzerland"]["coverage"]
    lines.extend(
        [
            "",
            f"*Note:* The difference between cleaned (`{pooled_cln_auc}`) and form-eligible (`{pooled_elig_auc}`) pooled ROC-AUC reflects **selection bias and hospital dropout** (Switzerland `{swz_elig['n_eligible_11']}/{swz_elig['n_total']}` excluded completely; Hungarian drops mostly lower-risk missing-`slope` rows), not a causal effect of imputation.",
        ]
    )
    return "\n".join(lines)


def _replace_marked_block(text: str, start_marker: str, end_marker: str, new_body: str) -> str:
    pattern = re.compile(
        rf"({re.escape(start_marker)}\n)(.*?)(\n{re.escape(end_marker)})",
        re.DOTALL,
    )
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly 1 marker pair {start_marker} .. {end_marker} in README, found {len(matches)}."
        )
    return pattern.sub(rf"\g<1>{new_body}\g<3>", text, count=1)


def sync_readme_text(readme_text: str, metrics: dict[str, Any]) -> str:
    norm = readme_text.replace("\r\n", "\n").replace("\r", "\n")
    updated = _replace_marked_block(
        norm, INTERNAL_START, INTERNAL_END, render_internal_metrics_block(metrics)
    )
    updated = _replace_marked_block(
        updated, EXTERNAL_START, EXTERNAL_END, render_external_metrics_block(metrics)
    )
    return updated


def run_sync(
    *,
    readme_path: Path = DEFAULT_README,
    metrics_path: Path = DEFAULT_METRICS,
    check_only: bool = False,
) -> int:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    current_raw = readme_path.read_text(encoding="utf-8")
    current_norm = current_raw.replace("\r\n", "\n").replace("\r", "\n")
    expected_norm = sync_readme_text(current_norm, metrics)

    if current_norm == expected_norm:
        print(f"OK (README metrics match {metrics_path.name}): {readme_path}")
        return 0

    if check_only:
        print(f"DRIFT DETECTED: {readme_path} numerical blocks differ from {metrics_path}", file=sys.stderr)
        diff = difflib.unified_diff(
            current_norm.splitlines(keepends=True),
            expected_norm.splitlines(keepends=True),
            fromfile=str(readme_path),
            tofile=f"{readme_path} (expected from {metrics_path.name})",
        )
        sys.stderr.writelines(diff)
        return 1

    write_text_lf(readme_path, expected_norm)
    print(f"SYNCED README numerical blocks from {metrics_path} -> {readme_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync or check numerical README.md blocks against evaluation_metrics.json.")
    parser.add_argument("--check", action="store_true", help="Read-only check; exit 1 if README metrics drift.")
    parser.add_argument("--readme", type=Path, default=DEFAULT_README, help="Path to README.md.")
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS, help="Path to evaluation_metrics.json.")
    args = parser.parse_args(argv)
    return run_sync(
        readme_path=args.readme.resolve(),
        metrics_path=args.metrics.resolve(),
        check_only=bool(args.check),
    )


if __name__ == "__main__":
    raise SystemExit(main())
