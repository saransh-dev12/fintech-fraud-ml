"""Generate docs/RESULTS.md from measured metrics JSON."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fraud_ml.config import Config


def _f(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def write_results(cfg: Config, metrics: dict[str, Any], config_path: str) -> Path:
    """Write docs/RESULTS.md directly from measured metrics (no manual numbers)."""
    seed = metrics["seed"]
    command = f"python -m fraud_ml.cli train --config {config_path} --seed {seed}"
    audit = metrics["leakage_audit"]
    models = metrics["models"]
    calibration = metrics["calibration"]
    threshold = metrics["threshold"]
    final_model = metrics["final_model"]

    lines: list[str] = []
    lines.append("# Measured results")
    lines.append("")
    lines.append(
        "Every number in this file is generated from the run artifact "
        "`reports/metrics.json` produced by the command below."
    )
    lines.append("")
    lines.append("```bash")
    lines.append(command)
    lines.append("```")
    lines.append("")
    lines.append(f"- Seed: `{seed}`")
    lines.append(f"- Config: `{config_path}`")
    lines.append(f"- MLflow experiment: `{metrics['mlflow']['experiment_name']}` "
                 f"(`{metrics['mlflow']['tracking_uri']}`)")
    lines.append(
        f"- Selected base model (by validation PR-AUC): `{metrics['selected_base_model']}`"
    )
    lines.append(
        f"- Selected calibration (by validation log loss): "
        f"`{calibration['selected']}`"
    )
    lines.append(f"- Final model: `{final_model['name']}` (v{final_model['version']})")
    lines.append("")
    lines.append("## Data and time-aware split")
    lines.append("")
    lines.append(
        f"- Raw rows: {metrics['dataset']['raw_rows']:,}; duplicate feature vectors "
        f"removed (V1-V28 + Amount): "
        f"{metrics['dataset']['duplicate_rows_removed']:,} "
        f"(of which fraud: {metrics['dataset']['duplicate_fraud_rows_removed']:,}); "
        f"clean rows: {metrics['dataset']['clean_rows']:,}."
    )
    lines.append(
        f"- Leakage audit passed: **{audit['passed']}** "
        f"({sum(audit['checks'].values())}/{len(audit['checks'])} checks)."
    )
    lines.append("")
    lines.append("| Split | Rows | Frauds | Prevalence | Time range (s) |")
    lines.append("|---|---:|---:|---:|---|")
    for name in ["train", "val", "test"]:
        t = audit["time_ranges"][name]
        lines.append(
            f"| {name} | {audit['split_rows'][name]:,} | "
            f"{audit['split_fraud_counts'][name]:,} | "
            f"{audit['split_fraud_prevalence'][name]:.4%} | "
            f"{t[0]:,.0f} - {t[1]:,.0f} |"
        )
    lines.append("")
    lines.append("Audit checks:")
    lines.append("")
    for check, ok in audit["checks"].items():
        lines.append(f"- `{check}`: {'PASS' if ok else 'FAIL'}")
    lines.append("")
    lines.append("## Candidate models")
    lines.append("")
    lines.append(
        "PR-AUC (average precision) is the primary metric. Model selection uses "
        "validation PR-AUC only; test metrics are reported for every candidate for "
        "comparison. Imbalance variants: `_balanced` logistic uses `class_weight=balanced`; "
        "`xgb_weighted` uses `scale_pos_weight = negatives / positives` on train; "
        "`mlp_weighted` uses the same ratio as `pos_weight` in BCE loss."
    )
    lines.append("")
    lines.append(
        "| Model | Val PR-AUC | Val ROC-AUC | Val log loss | Test PR-AUC | "
        "Test ROC-AUC | Test Brier | Test log loss | Train s |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, res in models.items():
        v, t = res["val"], res["test"]
        lines.append(
            f"| {name} | {_f(v['pr_auc'])} | {_f(v['roc_auc'])} | {_f(v['log_loss'], 5)} | "
            f"{_f(t['pr_auc'])} | {_f(t['roc_auc'])} | {_f(t['brier'], 5)} | "
            f"{_f(t['log_loss'], 5)} | {res['train_seconds']:.2f} |"
        )
    lines.append("")
    lines.append("## Probability calibration")
    lines.append("")
    lines.append(
        f"Calibrators are fitted on the validation split for the selected base model "
        f"(`{metrics['selected_base_model']}`). The calibration method is chosen by "
        "validation log loss."
    )
    lines.append("")
    lines.append(
        "| Method | Val log loss | Val Brier | Val ECE | Test log loss | "
        "Test Brier | Test ECE |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for method, res in calibration["methods"].items():
        v, t = res["val"], res["test"]
        lines.append(
            f"| {method} | {_f(v['log_loss'], 5)} | {_f(v['brier'], 5)} | "
            f"{_f(v['ece'], 5)} | {_f(t['log_loss'], 5)} | {_f(t['brier'], 5)} | "
            f"{_f(t['ece'], 5)} |"
        )
    lines.append("")
    lines.append(
        f"Selected calibration: **{calibration['selected']}**. "
        "Reliability diagram: `reports/figures/calibration_test.png`."
    )
    lines.append("")
    lines.append("## Cost-based threshold")
    lines.append("")
    lines.append(
        f"Cost model: a false positive triggers a manual review costing "
        f"${threshold['fp_cost']:.2f}; a false negative costs the transaction's "
        f"`Amount` (chargeback loss). Threshold candidates are validation "
        "predicted probabilities; the threshold minimising validation total cost is "
        "selected, then applied unchanged to the test split."
    )
    lines.append("")
    sel = threshold["selection_validation"]
    lines.append(
        f"- Selected threshold: **{sel['threshold']:.6f}** "
        f"(validation expected cost ${sel['expected_cost']:.2f}, "
        f"validation alert rate {sel['expected_alert_rate']:.4%})."
    )
    lines.append("")
    lines.append("### Held-out test split at different decision rules")
    lines.append("")
    lines.append(
        "| Rule | Threshold | Precision | Recall | F1 | Alert rate | Missed frauds | "
        "False positives | Total cost | Cost / transaction |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rule, res in threshold["comparisons"].items():
        c = res["classification"]
        cost = res["cost"]
        lines.append(
            f"| {rule} | {c['threshold']:.6f} | {_f(c['precision'])} | "
            f"{_f(c['recall'])} | {_f(c['f1'])} | {c['alert_rate']:.4%} | "
            f"{c['fn']} | {c['fp']} | {cost['total_cost']:.2f} | "
            f"{cost['cost_per_transaction']:.5f} |"
        )
    lines.append("")
    tcost = threshold["test_cost"]
    lines.append(
        f"At the selected threshold on test: missed-fraud cost "
        f"${tcost['missed_fraud_cost']:.2f}, alert cost ${tcost['alert_cost']:.2f}, "
        f"savings vs. flagging nothing ${tcost['savings_vs_flag_none']:.2f}, "
        f"savings vs. flagging all ${tcost['savings_vs_flag_all']:.2f}."
    )
    lines.append("")
    lines.append("## Final artifact")
    lines.append("")
    lines.append(
        f"- Model bundle: `{final_model['path']}` "
        f"(features: {len(cfg.data.feature_columns)})."
    )
    lines.append(f"- Metrics JSON: `{cfg.artifacts.metrics_path}`.")
    lines.append(f"- Calibration figure: `{final_model['calibration_figure']}`.")
    lines.append(f"- Figures: `{cfg.artifacts.figures_dir}`.")
    lines.append(
        "- Serve locally: `make run` then `POST http://localhost:8000/score`."
    )
    lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("make setup")
    lines.append("make data")
    lines.append("make eda")
    lines.append("make train")
    lines.append("make test")
    lines.append("make lint")
    lines.append("```")
    lines.append("")
    out = Path(cfg.artifacts.results_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    return out
