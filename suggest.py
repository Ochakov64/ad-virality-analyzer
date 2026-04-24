#!/usr/bin/env python3
"""
LLM-powered edit suggestions based on neural activity timeline.
Usage:
  python suggest.py results/<slug>/results.json [--model claude|ollama] [--ollama-model MODEL]
"""

import argparse
import base64
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np


LABELS = {
    "emotional_salience": "Emotional Salience (arousal/excitement)",
    "reward_valence":     "Reward / Valence (pleasure/positive feeling)",
    "attention_acc":      "Attention ACC (sustained engagement)",
    "social_faces":       "Social / Faces (face processing, relatability)",
    "empathy_insula":     "Empathy / Insula (embodied feeling, empathy)",
}


def find_segments(peak_per_sec: list, tr_sec: float,
                  low_thresh: float = 0.25, high_thresh: float = 0.60,
                  min_run: int = 2) -> tuple:
    """Return (weak_segments, strong_segments) as lists of (start_s, end_s) tuples."""
    weak, strong = [], []
    n = len(peak_per_sec)

    def collect_runs(condition_mask):
        runs = []
        i = 0
        while i < n:
            if condition_mask[i]:
                j = i
                while j < n and condition_mask[j]:
                    j += 1
                if (j - i) >= min_run:
                    runs.append((round(i * tr_sec, 1), round(j * tr_sec, 1)))
                i = j
            else:
                i += 1
        return runs

    arr = np.array(peak_per_sec)
    weak   = collect_runs(arr < low_thresh)
    strong = collect_runs(arr > high_thresh)
    return weak, strong


def extract_frame(video_path: Path, timestamp_s: float) -> bytes | None:
    """Extract a single JPEG frame from video at given timestamp."""
    if not video_path.exists():
        return None
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        out = f.name
    result = subprocess.run(
        ["ffmpeg", "-ss", str(timestamp_s), "-i", str(video_path),
         "-frames:v", "1", "-q:v", "5", out, "-y"],
        capture_output=True
    )
    if result.returncode != 0:
        return None
    frame = Path(out)
    data = frame.read_bytes() if frame.exists() else None
    frame.unlink(missing_ok=True)
    return data


def build_prompt(result: dict, weak: list, strong: list) -> str:
    scores = result["scores"]
    video_name = Path(result["video"]).name
    dur = result.get("duration_sec", "?")
    tr = result.get("tr_sec", 2.0)

    roi_lines = "\n".join(
        f"  {LABELS.get(k, k)}: {v:.3f} (ReLU Z-score above brain baseline)"
        for k, v in scores["per_roi"].items()
    )

    weak_lines = "\n".join(
        f"  {s:.1f}s – {e:.1f}s  ({round(e-s,1)}s)" for s, e in weak
    ) or "  None detected"

    strong_lines = "\n".join(
        f"  {s:.1f}s – {e:.1f}s  ({round(e-s,1)}s)" for s, e in strong
    ) or "  None detected"

    peak_t = scores.get("peak_timestep", 0)
    peak_sec = round(peak_t * tr, 1)

    hook     = scores.get("hook_score", "N/A")
    ret_org  = scores.get("retention_virality_organic", "N/A")
    ret_ad   = scores.get("retention_virality_ad", "N/A")

    return f"""You are a video editor and neuroscience-informed content strategist.

Below are results from TRIBE v2 — Meta's brain encoding model trained on fMRI data from 700+ people watching videos. It predicts cortical surface activation (20,000 brain vertices) in response to visual, audio, and speech content. Higher Z-scores mean the brain is more activated above its own average.

VIDEO: {video_name}
DURATION: {dur}s
VIRALITY SCORE: {scores['virality_proxy']}/100  [{scores['label']}]
HOOK SCORE (first 3s): {hook}/100
RETENTION organic: {ret_org}/100  |  RETENTION as ad: {ret_ad}/100
PEAK EMOTIONAL MOMENT: {peak_sec}s into the video

MEAN NEURAL ACTIVATION BY BRAIN REGION:
{roi_lines}

WEAK SEGMENTS (low neural activation — viewers' brains disengage here):
{weak_lines}

STRONG SEGMENTS (high neural activation — brain is maximally engaged):
{strong_lines}

Your task:
1. Identify 2-4 specific edit suggestions tied to the weak segments above. Reference exact timestamps. Explain WHAT the brain data shows and WHY it suggests an edit.
2. Note 1-2 strongest moments that should be kept or featured more prominently.
3. If the hook score is below 60, give a specific recommendation for improving the opening 3 seconds.
4. Give one structural recommendation (pacing, cuts, length).
5. Be specific and actionable. Reference exact timestamps. Don't be vague.

Format your response with these sections:
✂  CUT / SHORTEN
⚡  KEEP / AMPLIFY
🎬  HOOK FIX (if hook < 60)
📐  STRUCTURE
"""


def call_claude(prompt: str, frames: list[bytes]) -> str:
    import anthropic
    client = anthropic.Anthropic()

    content = []
    for i, frame_bytes in enumerate(frames[:4]):
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": base64.standard_b64encode(frame_bytes).decode(),
            }
        })
        content.append({"type": "text", "text": f"[Frame at weak segment {i+1}]"})

    content.append({"type": "text", "text": prompt})

    response = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=1024,
        messages=[{"role": "user", "content": content}]
    )
    return response.content[0].text


def call_ollama(prompt: str, frames: list[bytes], model: str) -> str:
    import ollama

    # Check if model supports vision by attempting with images first
    if frames:
        try:
            images = [f for f in frames[:2]]
            response = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": prompt, "images": images}]
            )
            return response["message"]["content"]
        except Exception:
            pass

    # Text-only fallback
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"]


def print_suggestions(video_name: str, scores: dict, suggestions: str):
    w = 62
    print("\n" + "=" * w)
    print(f"  EDIT SUGGESTIONS — {video_name}")
    print(f"  Virality: {scores['virality_proxy']}/100 [{scores['label']}]", end="")
    hook = scores.get("hook_score")
    if hook is not None:
        print(f"   Hook: {hook}/100", end="")
    print()
    print("=" * w)
    print(suggestions)
    print("=" * w + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results_json", help="Path to results.json")
    parser.add_argument("--model", choices=["claude", "ollama"], default="claude")
    parser.add_argument("--ollama-model", default="qwen3.5:122b",
                        help="Ollama model name (default: qwen3.5:122b)")
    args = parser.parse_args()

    results_path = Path(args.results_json)
    result = json.loads(results_path.read_text())
    scores = result["scores"]
    tr_sec = result.get("tr_sec", 2.0)

    peak_per_sec = scores.get("peak_per_sec", [])
    weak, strong = find_segments(peak_per_sec, tr_sec)

    video_path = results_path.parent / "video.mp4"
    frames = []
    if video_path.exists() and weak:
        print("Extracting frames at weak segments...")
        for start_s, end_s in weak[:4]:
            mid = (start_s + end_s) / 2
            frame = extract_frame(video_path, mid)
            if frame:
                frames.append(frame)
        print(f"  {len(frames)} frame(s) extracted")

    prompt = build_prompt(result, weak, strong)

    print(f"Calling {args.model} for edit suggestions...")
    if args.model == "claude":
        suggestions = call_claude(prompt, frames)
    else:
        suggestions = call_ollama(prompt, frames, args.ollama_model)

    video_name = Path(result["video"]).name
    print_suggestions(video_name, scores, suggestions)

    out_path = results_path.parent / "suggestions.txt"
    out_path.write_text(suggestions)
    print(f"Suggestions saved → {out_path}")


if __name__ == "__main__":
    main()
