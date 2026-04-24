#!/usr/bin/env python3
"""
Visualize emotion analysis results.
Usage: python report.py results.json [output_dir]
Generates: emotion_timeline.png, retention_curve.png, brain_mean.png, brain_peak.png
"""

import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


COLORS = {
    "emotional_salience": "#e74c3c",
    "reward_valence":     "#2ecc71",
    "attention_acc":      "#3498db",
    "social_faces":       "#9b59b6",
    "empathy_insula":     "#e67e22",
}

LABELS = {
    "emotional_salience": "Emotional Salience",
    "reward_valence":     "Reward / Valence",
    "attention_acc":      "Attention (ACC)",
    "social_faces":       "Social / Faces",
    "empathy_insula":     "Empathy / Insula",
}


def _display_name(result: dict) -> str:
    vp = Path(result["video"])
    return (
        vp.parent.name.replace("_", " ").title()
        if vp.name == "video.mp4"
        else vp.name
    )


def print_summary(result: dict):
    scores = result["scores"]
    dur    = result.get("duration_sec", "?")
    w = 54
    print("\n" + "=" * w)
    print(f"  VIDEO : {_display_name(result)}")
    print(f"  LENGTH: {dur}s  |  {result['n_timesteps']} timesteps  |  TR={result.get('tr_sec','?')}s")
    print("-" * w)
    print("  EMOTION SCORES  (0 = brain baseline, >0 = above average, >1 = strongly activated)")
    for roi, score in scores["per_roi"].items():
        filled = int(score * 11)
        bar    = "█" * filled
        name   = LABELS.get(roi, roi).ljust(26)
        flag   = " ▲" if score > 0.5 else ""
        print(f"  {name} {score:.2f}  {bar}{flag}")
    print("-" * w)
    vp    = scores["virality_proxy"]
    label = scores["label"]
    color = "\033[96m" if label == "VIRAL" else "\033[92m" if label == "HIGH" else "\033[93m" if label == "MEDIUM" else "\033[91m"
    reset = "\033[0m"
    print(f"  VIRALITY PROXY : {color}{vp}/100  [{label}]{reset}")

    peak_t = scores.get("peak_timestep")
    tr     = result.get("tr_sec", 2.0)
    if peak_t is not None:
        peak_sec = round(peak_t * tr, 1)
        mins, secs = divmod(int(peak_sec), 60)
        print(f"  PEAK MOMENT    : {peak_sec}s  ({mins}m{secs:02d}s into the video)")
    hook = scores.get("hook_score")
    if hook is not None:
        hook_label = "strong" if hook > 60 else "moderate" if hook > 30 else "weak"
        print(f"  HOOK (0–3s)    : {hook}/100  [{hook_label}]")
    ret_org = scores.get("retention_virality_organic")
    ret_ad  = scores.get("retention_virality_ad")
    if ret_org is not None:
        print(f"  RETENTION      : organic={ret_org}/100  ad={ret_ad}/100")
    print("=" * w)

    # Print suggestions inline if they exist
    suggestions_path = Path(result["video"]).parent / "suggestions.txt"
    if not suggestions_path.exists():
        # Also check relative to cwd
        suggestions_path = Path("results") / Path(result["video"]).parent.name / "suggestions.txt"
    if suggestions_path.exists():
        print(f"\n{'─' * w}")
        print("  EDIT SUGGESTIONS")
        print(f"{'─' * w}")
        for line in suggestions_path.read_text().splitlines():
            print(f"  {line}")
        print(f"{'─' * w}")
    print()


def _compute_raw_z_from_npy(npy_path: Path, roi_keys: list) -> dict | None:
    """Load raw brain preds and recompute Z-scores for plotting (no ReLU clip)."""
    if not npy_path.exists():
        return None
    from analyze import get_emotion_roi_vertices
    preds   = np.load(npy_path)
    mean    = preds.mean(axis=1, keepdims=True)
    std     = preds.std(axis=1, keepdims=True) + 1e-8
    preds_z = (preds - mean) / std
    try:
        roi_vertices = get_emotion_roi_vertices()
    except Exception:
        return None
    raw: dict = {}
    for roi_name, vertices in roi_vertices.items():
        if roi_name not in roi_keys:
            continue
        valid = [v for v in vertices if v < preds_z.shape[1]]
        if not valid:
            continue
        raw[roi_name] = preds_z[:, valid].mean(axis=1).tolist()
    return raw if raw else None


def plot_timeline(result: dict, out_path: Path):
    timeline  = result["timeline"]
    scores    = result["scores"]
    n         = result["n_timesteps"]
    tr        = result.get("tr_sec", 2.0)
    time_axis = np.arange(n) * tr

    # Use raw Z-scores from .npy so full curve (including below-baseline) is visible.
    npy_path  = out_path.parent / "results.npy"
    plot_data = _compute_raw_z_from_npy(npy_path, list(timeline.keys())) or timeline

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8),
                                   gridspec_kw={"height_ratios": [2, 1]})
    fig.suptitle(f"Emotional Analysis — {_display_name(result)}", fontsize=13, fontweight="bold")

    for roi, values in plot_data.items():
        t = time_axis[:len(values)]
        ax1.plot(t, values, label=LABELS.get(roi, roi),
                 color=COLORS.get(roi, "#95a5a6"), linewidth=1.5, alpha=0.7)

    # Peak virality signal (ReLU-clipped, always ≥ 0)
    peak = scores.get("peak_per_sec")
    if peak:
        t = time_axis[:len(peak)]
        ax1.plot(t, peak, color="#1a1a1a", linewidth=2.5, alpha=0.95,
                 label="Peak (virality signal)", linestyle="-")

    # Hook window: shade first 3 seconds
    hook      = scores.get("hook_score")
    hook_end  = min(3.0, time_axis[-1])
    ax1.axvspan(0, hook_end, alpha=0.10, color="#f39c12", zorder=0)
    if hook is not None:
        hook_label = "strong" if hook > 60 else "moderate" if hook > 30 else "weak"
        ymax = max(
            (max(v) for v in plot_data.values() if v),
            default=1.0
        )
        ax1.text(
            hook_end / 2, ymax * 0.92,
            f"Hook\n{hook}/100\n[{hook_label}]",
            ha="center", va="top", fontsize=8, color="#b7770d",
            bbox=dict(boxstyle="round,pad=0.3", fc="#fef9e7", ec="#f39c12", alpha=0.85)
        )

    ax1.axhline(0.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.6, label="Brain baseline (Z=0)")
    ax1.set_xlabel("Time (seconds)")
    ax1.set_ylabel("Z-score (above/below brain average)")
    ax1.set_title("Emotion Region Activation Over Time")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(alpha=0.25)

    roi_scores = scores["per_roi"]
    keys   = list(roi_scores.keys())
    vals   = list(roi_scores.values())
    colors = [COLORS.get(k, "#95a5a6") for k in keys]

    bars = ax2.bar(range(len(keys)), vals, color=colors, alpha=0.82, width=0.55)
    ax2.axhline(0.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
    ax2.set_xticks(range(len(keys)))
    ax2.set_xticklabels([LABELS.get(k, k).replace(" (", "\n(") for k in keys], fontsize=8.5)
    ax2.set_ylabel("Mean Activation (ReLU Z-score)")
    ax2.set_ylim(bottom=0, top=max(vals) * 1.25 if vals else 1.0)
    ax2.grid(axis="y", alpha=0.25)
    ax2.set_title(f"Overall Profile  |  Virality Score: {scores['virality_proxy']}/100  [{scores['label']}]")

    for bar, val in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{val:.2f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Timeline plot  → {out_path}")
    plt.close()


def plot_retention(result: dict, out_path: Path):
    """
    Retention curve chart:
    - Top panel: raw neural peak signal over time (Z-score)
    - Bottom panel: expected % of viewers still watching (organic vs ad model)
      with the "engagement density" shaded — what the audience actually experiences
    """
    scores    = result["scores"]
    n         = result["n_timesteps"]
    tr        = result.get("tr_sec", 2.0)
    time_axis = np.arange(n) * tr

    peak = scores.get("peak_per_sec")
    if not peak:
        return
    peak_arr = np.array(peak[:n])

    # Retention curves: R(t) = e^(-λt)
    lam_org = 0.05
    lam_ad  = 0.15
    R_org   = np.exp(-lam_org * time_axis) * 100   # % viewers remaining
    R_ad    = np.exp(-lam_ad  * time_axis) * 100

    # Engagement density: neural signal × fraction of audience still present
    eng_org = peak_arr * (R_org / 100)
    eng_ad  = peak_arr * (R_ad  / 100)

    hook     = scores.get("hook_score", 0)
    ret_org  = scores.get("retention_virality_organic", 0)
    ret_ad   = scores.get("retention_virality_ad", 0)
    hook_end = min(3.0, time_axis[-1])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7),
                                   gridspec_kw={"height_ratios": [1, 1]},
                                   sharex=True)
    fig.suptitle(f"Hook & Retention Analysis — {_display_name(result)}",
                 fontsize=13, fontweight="bold")

    # ── Top: neural peak signal ──────────────────────────────────────────────
    ax1.fill_between(time_axis, peak_arr, alpha=0.25, color="#1a1a1a")
    ax1.plot(time_axis, peak_arr, color="#1a1a1a", linewidth=2.0, label="Peak neural signal (ReLU Z)")
    ax1.axvspan(0, hook_end, alpha=0.12, color="#f39c12", zorder=0, label="Hook window (0–3s)")
    ax1.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

    hook_label = "strong" if hook > 60 else "moderate" if hook > 30 else "weak"
    ax1.text(
        hook_end / 2, ax1.get_ylim()[1] if ax1.get_ylim()[1] > 0 else peak_arr.max() * 0.9,
        f"Hook: {hook}/100\n[{hook_label}]",
        ha="center", va="top", fontsize=8.5, color="#b7770d",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fef9e7", ec="#f39c12", alpha=0.85)
    )
    ax1.set_ylabel("Peak Z-score (virality signal)")
    ax1.set_title("Neural Engagement Signal Over Time")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(alpha=0.2)
    ax1.set_ylim(bottom=0)

    # ── Bottom: retention curves + engagement density ─────────────────────────
    ax2b = ax2.twinx()

    ax2.fill_between(time_axis, eng_org * 100, alpha=0.18, color="#27ae60",
                     label=f"Organic engagement density  (score: {ret_org}/100)")
    ax2.fill_between(time_axis, eng_ad  * 100, alpha=0.18, color="#e67e22",
                     label=f"Ad engagement density        (score: {ret_ad}/100)")
    ax2.plot(time_axis, eng_org * 100, color="#27ae60", linewidth=1.5)
    ax2.plot(time_axis, eng_ad  * 100, color="#e67e22", linewidth=1.5)
    ax2.set_ylabel("Engagement density\n(neural × audience %)", color="#333")
    ax2.set_ylim(bottom=0)
    ax2.grid(alpha=0.2)

    ax2b.plot(time_axis, R_org, color="#27ae60", linewidth=1.2, linestyle="--",
              alpha=0.6, label="Organic viewers remaining %")
    ax2b.plot(time_axis, R_ad,  color="#e67e22", linewidth=1.2, linestyle="--",
              alpha=0.6, label="Ad viewers remaining %")
    ax2b.set_ylabel("Viewers still watching (%)", color="#666")
    ax2b.set_ylim(0, 110)
    ax2b.tick_params(axis="y", labelcolor="#666")

    ax2.axvspan(0, hook_end, alpha=0.08, color="#f39c12", zorder=0)
    ax2.set_xlabel("Time (seconds)")
    ax2.set_title("Audience Retention Model  ·  organic λ=0.05  /  ad λ=0.15")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Retention plot → {out_path}")
    plt.close()


def plot_brain(result: dict, preds_path: Path, out_dir: Path):
    """Render mean brain activation map and peak-moment brain map."""
    if not preds_path.exists():
        print(f"Skipping brain plot: {preds_path} not found (re-run analyze.py)")
        return

    try:
        from tribev2.plotting import PlotBrainNilearn
    except ImportError:
        print("Skipping brain plot: tribev2.plotting not available")
        return

    print("Rendering brain surface plots...")
    preds    = np.load(preds_path)
    mean_act = preds.mean(axis=0)

    timeline = result["timeline"]
    combined = np.mean([vals for vals in timeline.values()], axis=0)
    peak_t   = int(np.argmax(combined))
    peak_act = preds[peak_t]

    plotter = PlotBrainNilearn(mesh="fsaverage5", inflate="half")
    dn      = _display_name(result)

    for data, label, fname in [
        (mean_act, "Mean Brain Activation (full video)", "brain_mean.png"),
        (peak_act, f"Peak Emotional Moment  (t={peak_t}, ~{peak_t * result.get('tr_sec', 2):.1f}s)", "brain_peak.png"),
    ]:
        fig, axes = plotter.get_fig_axes(views=["left", "right", "dorsal"])
        plotter.plot_surf(
            signals=data, axes=axes,
            views=["left", "right", "dorsal"],
            cmap="hot", norm_percentile=95,
        )
        fig.suptitle(f"{dn} — {label}", fontsize=10)
        out = out_dir / fname
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Brain plot       → {out}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python report.py results.json [output_dir]")
        sys.exit(1)

    results_path = Path(sys.argv[1])
    out_dir      = Path(sys.argv[2]) if len(sys.argv) > 2 else results_path.parent

    result     = json.loads(results_path.read_text())
    preds_path = results_path.with_suffix(".npy")

    print_summary(result)
    plot_timeline(result, out_dir / "emotion_timeline.png")
    plot_retention(result, out_dir / "retention_curve.png")
    plot_brain(result, preds_path, out_dir)

    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()
