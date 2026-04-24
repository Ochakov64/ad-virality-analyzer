#!/usr/bin/env python3
"""
Video Emotion Analyzer — single entry point
Usage:
  python run.py <youtube_url>
  python run.py <path/to/video.mp4>
  python run.py <path/to/image.jpg>
"""

import sys
import json
import shutil
import subprocess
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".gif"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def is_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://")


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def image_to_video(image_path: Path, out_path: Path, duration: int = 5):
    """Loop a still image into a short silent video so TRIBE v2 can process it."""
    print(f"Converting image to {duration}s video clip...")
    subprocess.run([
        "ffmpeg", "-loop", "1",
        "-i", str(image_path),
        "-c:v", "libx264", "-t", str(duration),
        "-pix_fmt", "yuv420p", "-vf", "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2",
        str(out_path), "-y"
    ], check=True, capture_output=True)


def slugify(title: str) -> str:
    import re
    title = title.lower().strip()
    title = re.sub(r"[^\w\s-]", "", title)
    title = re.sub(r"[\s_-]+", "_", title)
    return title[:50].strip("_")


def get_video_title(url: str) -> str:
    result = subprocess.run(
        ["yt-dlp", "--get-title", url],
        capture_output=True, text=True
    )
    return result.stdout.strip().split("\n")[0] if result.stdout.strip() else "video"


def download(url: str, out_path: Path):
    print(f"Downloading: {url}")
    raw = out_path.with_name("_raw.mp4")
    subprocess.run([
        "yt-dlp", "-f", "bestvideo[height<=720]+bestaudio",
        "--merge-output-format", "mp4",
        "-o", str(raw), url
    ], check=True)
    print("Converting to H.264...")
    subprocess.run([
        "ffmpeg", "-i", str(raw),
        "-c:v", "libx264", "-c:a", "aac", "-crf", "23",
        str(out_path), "-y"
    ], check=True, capture_output=True)
    raw.unlink(missing_ok=True)


def run_analyze(video_path: Path, results_dir: Path):
    script = Path(__file__).parent / "analyze.py"
    subprocess.run(
        [sys.executable, str(script),
         str(video_path), str(results_dir / "results.json")],
        check=True
    )


def run_report(results_dir: Path):
    script = Path(__file__).parent / "report.py"
    env_patch = {"MPLBACKEND": "Agg"}
    import os
    env = {**os.environ, **env_patch}
    subprocess.run(
        [sys.executable, str(script),
         str(results_dir / "results.json"), str(results_dir)],
        env=env, check=True
    )


def print_comparison():
    """Print a comparison table of all analyzed videos."""
    folders = sorted(RESULTS_DIR.glob("*/results.json"))
    if len(folders) < 2:
        return
    print("\n" + "=" * 62)
    print("  COMPARISON TABLE")
    print(f"  {'Video':<28} {'Salience':>8} {'Social':>7} {'Attn':>6} {'Viral':>7} {'Label'}")
    print("-" * 62)
    rows = []
    for f in folders:
        try:
            r = json.loads(f.read_text())
            s = r["scores"]["per_roi"]
            rows.append((
                f.parent.name,
                s.get("emotional_salience", 0),
                s.get("social_faces", 0),
                s.get("attention_acc", 0),
                r["scores"]["virality_proxy"],
                r["scores"]["label"],
            ))
        except Exception:
            continue
    rows.sort(key=lambda x: -x[4])
    for name, sal, soc, att, vp, label in rows:
        color = "\033[96m" if label == "VIRAL" else "\033[92m" if label == "HIGH" else "\033[93m" if label == "MEDIUM" else "\033[91m"
        reset = "\033[0m"
        print(f"  {name:<28} {sal:>8.2f} {soc:>7.2f} {att:>6.2f} {color}{vp:>6.1f}  {label}{reset}")
    print("=" * 62 + "\n")


def run_suggest(results_dir: Path, model: str, ollama_model: str):
    script = Path(__file__).parent / "suggest.py"
    import os
    cmd = [sys.executable, str(script),
           str(results_dir / "results.json"),
           "--model", model,
           "--ollama-model", ollama_model]
    subprocess.run(cmd, env=os.environ.copy(), check=True)


def main():
    if len(sys.argv) < 2:
        print("Usage: python run.py <youtube_url_or_video_file> [--model claude|ollama] [--ollama-model MODEL]")
        sys.exit(1)

    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("source")
    parser.add_argument("--model", choices=["claude", "ollama"], default="claude")
    parser.add_argument("--ollama-model", default="qwen3.5:122b")
    parser.add_argument("--no-suggest", action="store_true",
                        help="Skip LLM edit suggestions")
    args, _ = parser.parse_known_args()
    source = args.source
    RESULTS_DIR.mkdir(exist_ok=True)

    # Determine folder name and video path
    if is_url(source):
        print("Fetching video title...")
        title  = get_video_title(source)
        slug   = slugify(title)
        folder = RESULTS_DIR / slug
        folder.mkdir(exist_ok=True)
        video  = folder / "video.mp4"
        print(f"Saving to: results/{slug}/")
        if not video.exists():
            download(source, video)
        else:
            print("Video already downloaded, skipping.")
    else:
        source_path = Path(source).resolve()
        if not source_path.exists():
            print(f"Error: file not found — {source}")
            sys.exit(1)
        # If file is already inside results/, reuse that folder name
        try:
            rel = source_path.relative_to(RESULTS_DIR.resolve())
            slug = rel.parts[0]
        except ValueError:
            slug = slugify(source_path.stem)
        folder = RESULTS_DIR / slug
        folder.mkdir(exist_ok=True)
        dest = folder / "video.mp4"
        if not dest.exists():
            if is_image(source_path):
                image_to_video(source_path, dest)
            else:
                shutil.copy2(source_path, dest)
        video = dest
        print(f"Saving to: results/{slug}/")

    # Analyze
    print("\nRunning brain analysis (this takes a while)...")
    run_analyze(video, folder)

    # Report
    print("Generating plots...")
    run_report(folder)

    # LLM edit suggestions
    if not args.no_suggest:
        print("Generating edit suggestions...")
        try:
            run_suggest(folder, args.model, args.ollama_model)
        except Exception as e:
            print(f"  Suggestions skipped: {e}")

    # Summary
    result = json.loads((folder / "results.json").read_text())
    scores = result["scores"]
    print(f"\nVirality score: {scores['virality_proxy']}/100  [{scores['label']}]")
    hook = scores.get("hook_score")
    if hook is not None:
        print(f"Hook score    : {hook}/100")
    print(f"Plots saved in: results/{slug}/")

    print_comparison()


if __name__ == "__main__":
    main()
