#!/usr/bin/env python3
"""
Video Emotion Analyzer — TRIBE v2 pipeline
Usage: python analyze.py <video.mp4> [output.json]
"""

import sys
import json
import subprocess
import numpy as np
from pathlib import Path


def load_model():
    from tribev2 import TribeModel
    print("Loading TRIBE v2 (first run downloads ~several GB of weights)...")
    return TribeModel.from_pretrained("facebook/tribev2", cache_folder="./model_cache")


def get_emotion_roi_vertices() -> dict:
    """Map emotion-relevant cortical parcels to fsaverage5 vertex indices."""
    from nilearn import datasets

    print("Loading Destrieux surface atlas on fsaverage5...")
    destrieux = datasets.fetch_atlas_surf_destrieux()
    labels = [
        l.decode() if isinstance(l, bytes) else l
        for l in destrieux["labels"]
    ]

    # Cortical parcels proxying emotion-relevant circuits.
    # Amygdala is subcortical; temporal pole is the nearest cortical proxy.
    roi_definitions = {
        "emotional_salience": ["Pole_temporal", "G_oc-temp_lat-fusifor"],
        "reward_valence":     ["G_front_medial", "S_suborbital"],
        "attention_acc":      ["G_and_S_cingul-Ant", "G_cingul-Post-ventral"],
        "social_faces":       ["G_oc-temp_lat-fusifor", "G_temp_sup-Lateral"],
        "empathy_insula":     ["G_Ins_lg_and_S_cent_ins", "G_insular_short"],
    }

    n_left = len(destrieux["map_left"])  # 10242 for fsaverage5
    roi_vertices: dict = {}

    for roi_name, region_names in roi_definitions.items():
        vertices: list = []
        for region in region_names:
            for idx, label in enumerate(labels):
                if region.lower() in label.lower():
                    lv = np.where(destrieux["map_left"] == idx)[0]
                    rv = np.where(destrieux["map_right"] == idx)[0] + n_left
                    vertices.extend(lv.tolist())
                    vertices.extend(rv.tolist())
        if vertices:
            roi_vertices[roi_name] = sorted(set(vertices))
        else:
            print(f"  Warning: no vertices found for '{roi_name}'")

    print(f"ROI vertex counts: { {k: len(v) for k, v in roi_vertices.items()} }")
    return roi_vertices


def extract_emotion_timeline(preds: np.ndarray, roi_vertices: dict) -> tuple:
    """
    preds: (n_timesteps, n_vertices)
    Returns:
      timeline: {roi_name: [ReLU(Z) per timestep]}  — 0=baseline, >0=above average
      raw_z:    {roi_name: [Z per timestep]}         — for virality scoring
    """
    mean    = preds.mean(axis=1, keepdims=True)
    std     = preds.std(axis=1, keepdims=True) + 1e-8
    preds_z = (preds - mean) / std

    timeline: dict = {}
    raw_z: dict    = {}
    for roi_name, vertices in roi_vertices.items():
        valid = [v for v in vertices if v < preds_z.shape[1]]
        if not valid:
            continue
        roi_z = preds_z[:, valid].mean(axis=1)
        timeline[roi_name] = np.maximum(0.0, roi_z).tolist()
        raw_z[roi_name]    = roi_z.tolist()

    return timeline, raw_z


def compute_scores(timeline: dict, raw_z: dict) -> dict:
    """Aggregate emotion dimensions and compute a virality proxy.

    Uses raw Z-scores for virality so boring content scores near 0 and
    genuinely activating content scores high.
    Z=0 → baseline brain, Z=1 → 1 SD above average, Z=2 → strongly activated.

    At each second, take max Z across all 5 dimensions, then average over time.
    """
    mean_scores = {roi: float(np.mean(vals)) for roi, vals in timeline.items()}

    # Raw Z matrix for virality (discriminative)
    z_matrix      = np.array(list(raw_z.values()))   # (5, n_timesteps)
    peak_z        = z_matrix.max(axis=0)             # best-emotion Z per second
    virality_z    = float(peak_z.mean())             # avg peak Z across video

    # ReLU timeline for peak timestep display
    relu_matrix   = np.array(list(timeline.values()))
    peak_per_sec  = relu_matrix.max(axis=0)
    peak_timestep = int(np.argmax(peak_z))

    # Social multiplier: E[ReLU(N(0,1))] ≈ 0.40 is the neutral baseline.
    # sqrt softens extreme bonuses. Floor at 0.5 so face-free videos (count-
    # down timers, abstract visuals) aren't penalized to near-zero.
    social_relu = float(np.mean(list(timeline.get("social_faces", [0.40]))))
    social_mult = max(0.5, np.sqrt(social_relu / 0.40))

    # Z ceiling 1.0 — strong fMRI activation for engaging content, clamped 0-100
    virality_adj = virality_z * social_mult
    virality_pct = round(max(0, min(100, virality_adj / 1.0 * 100)), 1)

    return {
        "per_roi":        mean_scores,
        "peak_per_sec":   peak_per_sec.tolist(),
        "peak_timestep":  peak_timestep,
        "virality_proxy": virality_pct,
        "label":          "VIRAL" if virality_pct > 70 else "HIGH" if virality_pct > 50 else "MEDIUM" if virality_pct > 30 else "LOW",
    }


def compute_hook_score(raw_z: dict, tr_sec: float) -> float:
    """Peak Z in first 3 seconds — the skip/stay decision window for ads."""
    hook_frames = max(1, round(3.0 / tr_sec))
    z_matrix = np.array(list(raw_z.values()))   # (5, n_timesteps)
    hook_z = z_matrix[:, :hook_frames].max(axis=0).mean()
    return float(hook_z)


def retention_weighted_virality(raw_z: dict, tr_sec: float, is_ad: bool = False) -> float:
    """
    Weight each timestep by expected viewer retention at that moment.
    Exponential decay: ads lose viewers fast (λ=0.15), organic slower (λ=0.05).
    """
    lam = 0.15 if is_ad else 0.05
    z_matrix = np.array(list(raw_z.values()))   # (5, n_timesteps)
    peak_z = z_matrix.max(axis=0)               # best Z per timestep
    n = len(peak_z)
    times = np.arange(n) * tr_sec
    weights = np.exp(-lam * times)
    weights /= weights.sum()
    return float((peak_z * weights).sum())


def get_video_duration(video_path: Path) -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(video_path)],
        capture_output=True, text=True,
    )
    return float(probe.stdout.strip()) if probe.stdout.strip() else 0.0


def main():
    if len(sys.argv) < 2:
        print("Usage: python analyze.py <video.mp4> [output.json]")
        sys.exit(1)

    video_path  = Path(sys.argv[1])
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results.json")

    if not video_path.exists():
        print(f"Error: {video_path} not found")
        sys.exit(1)

    model = load_model()

    print(f"\nProcessing: {video_path.name}")
    df           = model.get_events_dataframe(video_path=str(video_path))
    preds, _     = model.predict(events=df)
    preds        = np.array(preds)
    print(f"Brain prediction shape: {preds.shape}  (timesteps × vertices)")

    # Save raw preds so re-analysis doesn't need re-inference
    preds_path = output_path.with_suffix(".npy")
    np.save(preds_path, preds)
    print(f"Raw predictions saved → {preds_path}")

    roi_vertices     = get_emotion_roi_vertices()
    timeline, raw_z  = extract_emotion_timeline(preds, roi_vertices)
    scores           = compute_scores(timeline, raw_z)

    actual_duration = get_video_duration(video_path)
    tr_sec = actual_duration / preds.shape[0] if preds.shape[0] else 2.0

    hook   = compute_hook_score(raw_z, tr_sec)
    ret_organic = retention_weighted_virality(raw_z, tr_sec, is_ad=False)
    ret_ad      = retention_weighted_virality(raw_z, tr_sec, is_ad=True)
    scores["hook_score"]                  = round(min(100, hook * 100), 1)
    scores["retention_virality_organic"]  = round(min(100, ret_organic / 1.0 * 100), 1)
    scores["retention_virality_ad"]       = round(min(100, ret_ad      / 1.0 * 100), 1)

    result = {
        "video":        str(video_path),
        "n_timesteps":  int(preds.shape[0]),
        "duration_sec": round(actual_duration, 2),
        "tr_sec":       round(tr_sec, 4),
        "timeline":     timeline,
        "scores":       scores,
    }

    output_path.write_text(json.dumps(result, indent=2))
    print(f"\nResults saved → {output_path}")
    print(f"Virality score: {scores['virality_proxy']}/100  ({scores['label']})")
    print(f"Run  python report.py results.json  to visualize.")


if __name__ == "__main__":
    main()
