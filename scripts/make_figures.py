"""Generate publication-ready figures for the NeurIPS report from repo results.

Reads real benchmark outputs under repos/{starter,hard,full}/ and writes
both vector .pdf and 300 DPI .png files into figures/:
    1. fig_ot_vs_acc        OT score vs. raw ResNet-18 accuracy (hard & full)
    2. fig_hard_comparison  Raw vs. post-cleaning accuracy on repos/hard
    3. fig_mmr_lambda       MMR lambda sensitivity on repos/hard
    4. fig_compute_cost     Same-machine runtime (full) & OT call scaling

Usage (from repo root):
    python scripts/make_figures.py
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures"
ENCODER_RUN = "dinov2_vits14_k3"

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#7F7F7F",
    "black": "#222222",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.8,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#DDDDDD",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.dpi": 150,
    })


def load_repo_data(name: str) -> dict:
    """Load manifest, combo_scores, ground_truth, selections, and summary."""
    repo_dir = ROOT / "repos" / name
    res_dir = repo_dir / "results" / ENCODER_RUN
    for req in (
        repo_dir / "manifest.csv",
        repo_dir / "truth.npz",
        res_dir / "combo_scores.csv",
        res_dir / "ground_truth.jsonl",
        res_dir / "selections.json",
        res_dir / "summary.json",
    ):
        if not req.exists():
            raise FileNotFoundError(f"Missing required file: {req}")

    with open(repo_dir / "manifest.csv", newline="") as f:
        manifest = {r["id"]: r for r in csv.DictReader(f)}

    truth = np.load(repo_dir / "truth.npz", allow_pickle=False)

    with open(res_dir / "combo_scores.csv", newline="") as f:
        combo_scores = list(csv.DictReader(f))
    if not combo_scores:
        raise ValueError(f"Empty combo_scores.csv in {res_dir}")

    gt_runs: dict[tuple[str, str], list[float]] = defaultdict(list)
    for line in (res_dir / "ground_truth.jsonl").read_text().splitlines():
        rec = json.loads(line)
        key = "+".join(sorted(rec["combo"]))
        if rec.get("acc_cifar10") is None:
            raise ValueError(f"Missing acc_cifar10 in {res_dir / 'ground_truth.jsonl'}")
        gt_runs[(key, rec["arm"])].append(float(rec["acc_cifar10"]))
    gt_acc = {k: float(np.mean(v)) for k, v in gt_runs.items()}

    selections = json.loads((res_dir / "selections.json").read_text())
    summary = json.loads((res_dir / "summary.json").read_text())
    summary_by_sel = {row["selector"]: row for row in summary["selectors"]}

    return {
        "name": name,
        "manifest": manifest,
        "truth": truth,
        "combo_scores": combo_scores,
        "gt_acc": gt_acc,
        "selections": selections,
        "summary": summary,
        "summary_by_sel": summary_by_sel,
    }


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def combo_category(combo_str: str, manifest: dict[str, dict]) -> str:
    types = {manifest[d]["type"] for d in combo_str.split("+")}
    if "ood" in types:
        return "ood"
    if "noisy" in types:
        return "noisy"
    if "overlap" in types:
        return "overlap"
    return "clean"


def exhaustive_from_csv(data: dict) -> dict:
    """Compute OT-best exhaustive stats from combo_scores.csv + ground_truth."""
    best_row = min(data["combo_scores"], key=lambda r: float(r["score"]))
    combo_key = "+".join(sorted(best_row["combo"].split("+")))
    acc_raw = data["gt_acc"][(combo_key, "raw")]
    acc_clean = data["gt_acc"][(combo_key, "clean")]
    keys = np.concatenate([data["truth"][d] for d in combo_key.split("+")])
    redund = 1.0 - len(np.unique(keys)) / len(keys)
    return {
        "pick": combo_key,
        "score": float(best_row["score"]),
        "acc_raw": acc_raw,
        "acc_clean": acc_clean,
        "redundancy": redund,
    }


# --------------------------------------------------------------------------
# Figure 1: OT Score vs. Raw Accuracy (hard & full)
# --------------------------------------------------------------------------

def make_fig_ot_vs_acc(hard: dict, full: dict) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=False)
    cats = [
        ("clean", "Clean / complementary only", PALETTE["blue"], "o"),
        ("overlap", "Contains overlap", PALETTE["purple"], "s"),
        ("noisy", "Contains label noise", PALETTE["orange"], "^"),
        ("ood", "Contains OOD (MNIST)", PALETTE["vermilion"], "X"),
    ]

    report = {}
    configs = [
        (axes[0], hard, r"$\mathbf{hard}$ ($n=7, k=3$, 35 subsets)"),
        (axes[1], full, r"$\mathbf{full}$ ($n=12, k=3$, 220 subsets)"),
    ]

    for ax, d, title in configs:
        scores_by_combo = {"+".join(sorted(r["combo"].split("+"))): float(r["score"])
                           for r in d["combo_scores"]}
        all_x = list(scores_by_combo.values())
        all_y = [d["gt_acc"][(c, "raw")] for c in scores_by_combo]
        x_span = max(all_x) - min(all_x)
        y_span = max(all_y) - min(all_y)
        for cat_key, label, color, marker in cats:
            xs, ys = [], []
            for combo, sc in scores_by_combo.items():
                if combo_category(combo, d["manifest"]) == cat_key:
                    xs.append(sc)
                    ys.append(d["gt_acc"][(combo, "raw")])
            if xs:
                ax.scatter(xs, ys, c=color, marker=marker, s=34, alpha=0.85,
                           edgecolors="white", linewidths=0.4, label=label, zorder=3)

        # Highlight one_shot and greedy (= exhaustive)
        os_row = d["summary_by_sel"]["one_shot"]
        gr_row = d["summary_by_sel"]["greedy"]
        ex_pick = exhaustive_from_csv(d)["pick"]
        assert gr_row["pick"] == ex_pick, f"Expected greedy == exhaustive on {d['name']}"

        os_x, os_y = scores_by_combo[os_row["pick"]], os_row["acc_raw"]
        gr_x, gr_y = scores_by_combo[gr_row["pick"]], gr_row["acc_raw"]

        ax.scatter([gr_x], [gr_y], s=140, facecolors="none", edgecolors=PALETTE["black"],
                   linewidths=1.6, marker="*", zorder=5)
        if os_row["pick"] == gr_row["pick"]:
            ax.annotate(
                f"One-Shot = Greedy = Exhaustive\n({gr_row['pick']}, {gr_y:.3f})",
                xy=(gr_x, gr_y), xytext=(gr_x + 0.14 * x_span, gr_y - 0.12 * y_span),
                fontsize=7.5, fontweight="bold", color=PALETTE["black"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["black"], lw=0.9),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
                zorder=6,
            )
        else:
            ax.scatter([os_x], [os_y], s=95, facecolors="none", edgecolors=PALETTE["vermilion"],
                       linewidths=1.5, marker="D", zorder=5)
            ax.annotate(
                f"Greedy = Exhaustive\n({gr_row['pick']}, {gr_y:.3f})",
                xy=(gr_x, gr_y), xytext=(gr_x + 0.14 * x_span, gr_y - 0.08 * y_span),
                fontsize=7.5, fontweight="bold", color=PALETTE["black"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["black"], lw=0.9),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
                zorder=6,
            )
            ax.annotate(
                f"One-Shot\n({os_row['pick']}, {os_y:.3f})",
                xy=(os_x, os_y), xytext=(os_x + 0.14 * x_span, os_y - 0.25 * y_span),
                fontsize=7.5, color=PALETTE["vermilion"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion"], lw=0.9),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
                zorder=6,
            )

        rho = d["summary"]["spearman"]
        ax.text(0.97, 0.96, f"Spearman $\\rho = {rho:+.3f}$", transform=ax.transAxes,
                ha="right", va="top", fontsize=8.2, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", alpha=0.92))
        ax.set_title(title)
        ax.set_xlabel("Pooled Class-Wise OT Distance (lower = better)")
        ax.set_xlim(min(all_x) - 0.05 * x_span, max(all_x) + 0.05 * x_span)
        ax.set_ylim(min(all_y) - 0.06 * y_span, max(all_y) + 0.08 * y_span)
        report[d["name"]] = {"spearman": rho, "one_shot": (os_x, os_y), "greedy": (gr_x, gr_y)}

    axes[0].set_ylabel("ResNet-18 Raw Test Accuracy (CIFAR-10)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=4, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_figure(fig, "fig_ot_vs_acc")
    return report


# --------------------------------------------------------------------------
# Figure 2: Stress-Test Comparison on repos/hard
# --------------------------------------------------------------------------

def make_fig_hard_comparison(hard: dict) -> list[dict]:
    ex = exhaustive_from_csv(hard)
    s_map = hard["summary_by_sel"]
    items = [
        ("One-Shot", s_map["one_shot"]),
        ("Dedup+1S", s_map["dedup_oneshot"]),
        ("Greedy", s_map["greedy"]),
        ("MMR-Ov\n($\\lambda=0.1$)", s_map["mmr_overlap_x0.1"]),
        ("MMR-Ov\n($\\lambda=1.0$)", s_map["mmr_overlap_x1"]),
        ("MMR-OT\n($\\lambda=0.1$)", s_map["mmr_ot_x0.1"]),
        ("MMR-OT\n($\\lambda=1.0$)", s_map["mmr_ot_x1"]),
        ("Exhaustive\n(OT Best)", ex),
        ("Random\n(20 draws)", s_map["random"]),
    ]

    labels = [x[0] for x in items]
    raw_vals = [x[1]["acc_raw"] for x in items]
    clean_vals = [x[1]["acc_clean"] for x in items]
    redund_vals = [x[1]["redundancy"] * 100.0 for x in items]

    x = np.arange(len(labels))
    w = 0.37

    fig, ax = plt.subplots(figsize=(9.2, 3.9))
    b1 = ax.bar(x - w / 2, raw_vals, width=w, color=PALETTE["blue"], label="Raw Accuracy", zorder=3)
    b2 = ax.bar(x + w / 2, clean_vals, width=w, color=PALETTE["sky"], edgecolor=PALETTE["blue"],
                linewidth=0.7, label="Post-Cleaning Accuracy", zorder=3)

    for i, (r_val, c_val, red) in enumerate(zip(raw_vals, clean_vals, redund_vals)):
        top = max(r_val, c_val)
        ax.text(x[i], top + 0.0022, f"{red:.0f}% red.", ha="center", va="bottom",
                fontsize=7.2, color=PALETTE["vermilion"] if red >= 40 else "#444444",
                fontweight="bold" if red >= 40 else "normal")

    ax.axhline(ex["acc_raw"], color=PALETTE["black"], linestyle=":", linewidth=1.0, alpha=0.6,
               label=f"Oracle OT-Best Raw ({ex['acc_raw']:.4f})", zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.785, 0.876)
    ax.set_ylabel("ResNet-18 Test Accuracy (CIFAR-10)")
    ax.set_title(r"$\mathbf{hard}$ Stress Test ($n=7, k=3$): Accuracy & Truth Redundancy (%)")
    ax.legend(loc="lower left", ncol=3)
    fig.tight_layout()
    save_figure(fig, "fig_hard_comparison")

    return [{"label": l.replace("\n", " "), "raw": r, "clean": c, "redund_pct": red}
            for l, r, c, red in zip(labels, raw_vals, clean_vals, redund_vals)]


# --------------------------------------------------------------------------
# Figure 3: MMR Lambda Sensitivity on repos/hard
# --------------------------------------------------------------------------

def make_fig_mmr_lambda(hard: dict) -> dict:
    lams = [0.1, 0.25, 0.5, 1.0]
    s_map = hard["summary_by_sel"]
    sel_json = hard["selections"]["selectors"]

    for mode in ("overlap", "ot"):
        for lm in lams:
            key = f"mmr_{mode}_x{lm:g}"
            assert "mnist" not in sel_json[key]["chosen"], f"Unexpected OOD pick in {key}"

    ov_raw = [s_map[f"mmr_overlap_x{lm:g}"]["acc_raw"] for lm in lams]
    ov_clean = [s_map[f"mmr_overlap_x{lm:g}"]["acc_clean"] for lm in lams]
    ot_raw = [s_map[f"mmr_ot_x{lm:g}"]["acc_raw"] for lm in lams]
    ot_clean = [s_map[f"mmr_ot_x{lm:g}"]["acc_clean"] for lm in lams]

    greedy_raw = s_map["greedy"]["acc_raw"]
    oneshot_raw = s_map["one_shot"]["acc_raw"]

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    xpos = np.arange(len(lams))

    ax.plot(xpos - 0.03, ov_raw, marker="o", markersize=6.5, linewidth=1.8,
            color=PALETTE["blue"], label="MMR-Overlap (Raw)", zorder=4)
    ax.plot(xpos - 0.03, ov_clean, marker="o", markersize=6.0, linewidth=1.5, linestyle="--",
            color=PALETTE["blue"], markerfacecolor="white", label="MMR-Overlap (Clean)", zorder=4)
    ax.plot(xpos + 0.03, ot_raw, marker="s", markersize=5.8, linewidth=1.8,
            color=PALETTE["green"], label="MMR-OT (Raw)", zorder=4)
    ax.plot(xpos + 0.03, ot_clean, marker="s", markersize=5.5, linewidth=1.5, linestyle="--",
            color=PALETTE["green"], markerfacecolor="white", label="MMR-OT (Clean)", zorder=4)

    ax.axhline(greedy_raw, color=PALETTE["black"], linestyle=":", linewidth=1.2,
               label=f"Greedy / Rank 1 ({greedy_raw:.4f})", zorder=2)
    ax.axhline(oneshot_raw, color=PALETTE["vermilion"], linestyle="-.", linewidth=1.2,
               label=f"One-Shot / Rank 14 ({oneshot_raw:.4f})", zorder=2)

    ax.axvline(1.5, color="#AAAAAA", linestyle="--", linewidth=0.9, zorder=1)
    ax.text(0.5, 0.8655, "Pick: c1+c2+ov50_c1\n(Rank 1, 16.7% red.)",
            ha="center", va="bottom", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F7F9FB", ec="#CCCCCC"))
    ax.text(2.5, 0.8655, "Pick: c1+c2+noisy9\n(Rank 3, 0.0% red.)",
            ha="center", va="bottom", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.25", fc="#F7F9FB", ec="#CCCCCC"))
    ax.text(0.98, 0.04, "0 / 8 MMR runs picked OOD (MNIST)", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["green"],
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["green"], alpha=0.9))

    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{lm:g}" for lm in lams])
    ax.set_xlabel(r"MMR Diversity Multiplier $\lambda_{\mathrm{mult}}$ (multiple of IQR spread)")
    ax.set_ylabel("ResNet-18 Test Accuracy (CIFAR-10)")
    ax.set_ylim(0.832, 0.874)
    ax.set_title(r"MMR $\lambda$ Sensitivity on $\mathbf{hard}$ ($n=7, k=3$)")
    ax.legend(loc="lower left", ncol=2, fontsize=7.3)
    fig.tight_layout()
    save_figure(fig, "fig_mmr_lambda")

    return {
        "lambdas": lams,
        "ov_raw": ov_raw,
        "ov_clean": ov_clean,
        "ot_raw": ot_raw,
        "ot_clean": ot_clean,
        "greedy_raw": greedy_raw,
        "oneshot_raw": oneshot_raw,
    }


# --------------------------------------------------------------------------
# Figure 4: Compute Cost (Wall-Clock Time on full + OT Calls Scaling)
# --------------------------------------------------------------------------

def make_fig_compute_cost(starter: dict, hard: dict, full: dict) -> dict:
    sel_full = full["selections"]["selectors"]

    os_secs = float(sel_full["one_shot"]["seconds"])
    os_calls = int(sel_full["one_shot"]["calls"])
    dedup_secs = float(sel_full["dedup_oneshot"]["seconds"])
    mmr_ov_secs = float(sel_full["mmr_overlap_x0.25"]["seconds"])
    mmr_ot_secs = float(sel_full["mmr_ot_x0.25"]["seconds"])
    gr_secs = float(sel_full["greedy"]["seconds"])
    gr_calls = int(sel_full["greedy"]["calls"])

    per_call_secs = (gr_secs - os_secs) / (gr_calls - os_calls)
    ex_est_secs = math.comb(12, 3) * per_call_secs

    panel_a_labels = [
        "One-Shot",
        "Dedup+1S",
        "MMR-Ov",
        "MMR-OT",
        "Greedy",
        "Exhaustive\n(Est. 1-thread)",
    ]
    panel_a_secs = [os_secs, dedup_secs, mmr_ov_secs, mmr_ot_secs, gr_secs, ex_est_secs]
    panel_a_colors = [
        PALETTE["sky"], PALETTE["purple"], PALETTE["blue"],
        PALETTE["green"], PALETTE["orange"], "#E0E0E0",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))

    x1 = np.arange(len(panel_a_labels))
    bars = ax1.bar(x1, panel_a_secs, width=0.62, color=panel_a_colors, edgecolor="#333333",
                   linewidth=0.8, zorder=3)
    bars[-1].set_hatch("//")
    bars[-1].set_linestyle("--")
    bars[-1].set_linewidth(1.1)

    ax1.set_yscale("log")
    ax1.set_ylim(100, 12000)
    for bar, sec in zip(bars, panel_a_secs):
        ax1.text(bar.get_x() + bar.get_width() / 2, sec * 1.12, f"{sec:.0f} s",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(panel_a_labels, fontsize=7.6)
    ax1.set_ylabel("Wall-Clock Time (seconds, log scale)")
    ax1.set_title(r"A. Same-Machine Runtime on $\mathbf{full}$ ($n=12, k=3$)")

    # Panel B: Cold-start OT call counts across starter (n=6), hard (n=7), full (n=12)
    repos = [("starter\n($n=6$)", 6), ("hard\n($n=7$)", 7), ("full\n($n=12$)", 12)]
    k = 3
    ns = [r[1] for r in repos]
    calls_one = [n for n in ns]
    calls_greedy = [sum(n - i for i in range(k)) for n in ns]
    calls_mmr_ot = [n + math.comb(n, 2) for n in ns]
    calls_ex = [math.comb(n, k) for n in ns]

    # Cross-check against actual recorded calls in selections.json
    assert full["selections"]["selectors"]["one_shot"]["calls"] == calls_one[2]
    assert full["selections"]["selectors"]["greedy"]["calls"] == calls_greedy[2]
    assert full["selections"]["selectors"]["mmr_ot_x0.25"]["calls"] == calls_mmr_ot[2]

    x2 = np.arange(len(repos))
    series = [
        ("One-Shot / MMR-Overlap ($n$)", calls_one, PALETTE["blue"], "o"),
        ("Greedy ($\\sum_{i=0}^{k-1}(n-i)$)", calls_greedy, PALETTE["orange"], "^"),
        ("MMR-OT ($n + \\binom{n}{2}$)", calls_mmr_ot, PALETTE["green"], "s"),
        ("Exhaustive ($\\binom{n}{k}$)", calls_ex, PALETTE["vermilion"], "D"),
    ]
    for label, vals, color, marker in series:
        ax2.plot(x2, vals, marker=marker, markersize=6, linewidth=1.8, color=color,
                 label=label, zorder=4)
        for xi, yi in zip(x2, vals):
            if (marker == "D" and xi == 0) or (marker == "s" and xi == 1) or (marker == "^" and xi == 0):
                ax2.text(xi, yi * 0.87, str(yi), ha="center", va="top",
                         fontsize=7.3, color=color, fontweight="bold")
            else:
                ax2.text(xi, yi * 1.13, str(yi), ha="center", va="bottom",
                         fontsize=7.3, color=color, fontweight="bold")

    ax2.set_yscale("log")
    ax2.set_ylim(4, 420)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([r[0] for r in repos])
    ax2.set_ylabel("Cold-Start OT Evaluations (log scale)")
    ax2.set_title(r"B. OT Evaluation Scaling ($k=3$)")
    ax2.legend(loc="upper left", fontsize=7.3)

    fig.tight_layout()
    save_figure(fig, "fig_compute_cost")

    return {
        "panel_a_secs": dict(zip([l.replace("\n", " ") for l in panel_a_labels], panel_a_secs)),
        "panel_b_calls": {
            "one_shot_mmr_ov": calls_one,
            "greedy": calls_greedy,
            "mmr_ot": calls_mmr_ot,
            "exhaustive": calls_ex,
        },
    }


def main() -> None:
    setup_style()
    starter = load_repo_data("starter")
    hard = load_repo_data("hard")
    full = load_repo_data("full")

    r1 = make_fig_ot_vs_acc(hard, full)
    r2 = make_fig_hard_comparison(hard)
    r3 = make_fig_mmr_lambda(hard)
    r4 = make_fig_compute_cost(starter, hard, full)

    print(f"Saved 4 figures (.pdf + .png) to {OUT_DIR}")
    print("\n1. fig_ot_vs_acc:", json.dumps(r1, indent=2))
    print("\n2. fig_hard_comparison:", json.dumps(r2, indent=2))
    print("\n3. fig_mmr_lambda:", json.dumps(r3, indent=2))
    print("\n4. fig_compute_cost:", json.dumps(r4, indent=2))


if __name__ == "__main__":
    main()
