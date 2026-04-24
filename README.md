# Video Emotion Analyzer

Predicts what a human brain will *feel* while watching a video — and tells you exactly where it gets bored, what's working, and how to fix the weak spots.

Powered by **TRIBE v2** (Meta AI) — a foundation model trained on fMRI brain scans from 700+ people watching real video content. Feed it any video and get per-second neural activation, a virality proxy score, brain surface maps, and LLM-generated edit suggestions.

---

## Example: McDonald's Super Bowl Ad

### Emotion Timeline

![McDonald's Emotion Timeline](examples/mcdonalds_emotion_timeline.png)

*Per-second activation of 5 emotion-relevant brain regions (ReLU Z-scores above baseline). The black line is the peak signal — the strongest emotion dimension at each moment. Y=0 means the brain is at its average; Y=1 means 1 standard deviation above average; Y=2 means strongly activated.*

### Brain Activation Map — Full Video Average

![McDonald's Brain Mean](examples/mcdonalds_brain_mean.png)

*Mean cortical surface activation across the entire 30-second ad. Warm colours (yellow/white) = high activation. Cooler colours = at or below baseline. Rendered on the fsaverage5 surface atlas (20,484 vertices).*

### Brain Activation Map — Peak Emotional Moment (t=3.9s)

![McDonald's Brain Peak](examples/mcdonalds_brain_peak.png)

*Cortical activation at the single most emotionally intense moment in the video. For this ad, the peak occurs at 3.9 seconds — right at the hook — and shows strong activation in the fusiform/superior temporal regions (social face processing).*

### Scores

```
======================================================
  VIDEO : video.mp4
  LENGTH: 30.09s  |  31 timesteps  |  TR=0.9707s
------------------------------------------------------
  EMOTION SCORES  (0 = brain baseline, >0 = above average, >1 = strongly activated)
  Emotional Salience         0.36  ███
  Reward / Valence           0.01
  Attention (ACC)            0.01
  Social / Faces             0.82  ████████ ▲
  Empathy / Insula           0.04
------------------------------------------------------
  VIRALITY PROXY : 100/100  [VIRAL]
  PEAK MOMENT    : 3.9s  (0m03s into the video)
  HOOK (0–3s)    : 100/100  [strong]
  RETENTION      : organic=98.1/100  ad=100/100
======================================================
```

### LLM Edit Suggestions

```
✂  CUT / SHORTEN
1. Trim the Outro (25.2s – 30.09s): high-activation window ends at 25.2s.
   The remaining 4.89s shows no strong neural engagement. Cut to 25.5s.
2. Compress the Transition Gap (21.4s – 23.3s): 1.9s drop outside strong
   segments. Add a hard cut at 21.4s to bridge back into activation.

⚡  KEEP / AMPLIFY
1. The Face-First Hook (0.0s – 21.4s): Social/Faces activation of 0.818 —
   highest metric in the report. Do not change camera framing here.
2. The Emotional Peak (3.9s): align sound design here; no competing overlays.

📐  STRUCTURE
Trim total duration to 26s. Strong activation ends at 25.2s — the final
5 seconds are neural dead weight that hurts retention density.
```

---

## How It Works

```
Video / URL / Image
       │
       ▼
  yt-dlp + ffmpeg          ← download, convert to H.264
       │
       ▼
  TRIBE v2 (Meta AI)       ← predicts fMRI brain activity
  LLaMA 3.2 (text)            per second, 20,484 cortical
  V-JEPA2 (video)             surface vertices
  Wav2Vec-BERT (audio)
       │
       ▼
  Destrieux Atlas          ← maps vertices to 5 emotion
                              brain regions
       │
       ▼
  ReLU Z-scores            ← per-second activation above
                              brain baseline (0 = average)
       │
       ├─► Virality score  ← peak Z × social multiplier
       ├─► Hook score       ← Z in first 3 seconds
       ├─► Retention score  ← Z weighted by viewer drop-off model
       ├─► Brain plots      ← surface renders via nilearn
       └─► LLM suggestions  ← Claude or Ollama reads the data
```

---

## Understanding the Scores

### Emotion Dimensions

| Dimension | Brain Regions | What It Captures |
|-----------|--------------|-----------------|
| **Emotional Salience** | Temporal pole, fusiform gyrus | Arousal, excitement, fear — anything that feels urgent |
| **Reward / Valence** | Medial prefrontal cortex, suborbital sulcus | Pleasure, positive feeling, wanting more |
| **Attention (ACC)** | Anterior cingulate cortex | Sustained focus, cognitive engagement |
| **Social / Faces** | Fusiform face area, superior temporal sulcus | Face processing, social content, relatability |
| **Empathy / Insula** | Long/short insular gyri | Embodied feeling, empathy, gut reaction |

Scores are **ReLU Z-scores**: `max(0, (roi_activation − whole_brain_mean) / std)` per timestep.
- `0.0` = brain region is at or below its average — nothing interesting happening
- `0.5` = half a standard deviation above average
- `1.0` = one SD above average — clearly activated
- `2.0+` = strongly activated (rare; exceptional content)

### Virality Score (0–100)

How likely this video is to be shared based on the emotional response it triggers in the brain.

**Formula:**
```
peak_z       = max across 5 emotion dims, per second
virality_z   = mean(peak_z) across the full video
social_relu  = mean ReLU activation of Social/Faces region
social_mult  = max(0.5, sqrt(social_relu / 0.40))   ← boosts face-heavy content
virality     = clamp(virality_z × social_mult × 100, 0, 100)
```

**Why social multiplier?** Neuroscience research consistently shows that social content (faces, people, human voices) dramatically increases sharing behaviour — viewers who see faces are more likely to share because social mirroring circuits activate. The sqrt keeps this boost gentle (not exponential). The floor of 0.5× ensures face-free content (abstract visuals, nature, animation) isn't wiped out — just slightly penalised.

**Rubric:**

| Score | Label | What it means |
|-------|-------|---------------|
| 0–30 | **LOW** | Brain stays near baseline — forgettable, unlikely to be shared |
| 30–50 | **MEDIUM** | Moderate engagement; may perform in niche audiences |
| 50–70 | **HIGH** | Clearly activating; strong candidate for organic sharing |
| 70–100 | **VIRAL** | Multiple emotion regions light up simultaneously; built for sharing |

### Hook Score (0–100)

Peak Z-score in the **first 3 seconds only**, scaled to 0–100.

The first 3 seconds determine whether a viewer stays or scrolls. On skippable YouTube ads, ~50% of viewers leave in the first 5 seconds. A low hook score means the brain isn't engaged at the critical skip/stay decision point — even if the rest of the video is great.

- `< 30` = weak hook — expect high drop-off
- `30–60` = moderate hook — some viewers will stay
- `> 60` = strong hook — brain activated before the skip button is relevant

### Retention Scores (0–100)

These are **not** measured from neural data alone — they combine neural activation with a mathematical model of how audiences drop off over time:

```
R(t) = e^(−λt)    (exponential decay)
  organic: λ = 0.05  → ~60% still watching at 10s
  ad:      λ = 0.15  → ~22% still watching at 10s

retention_score = weighted_mean(peak_z × R(t)) × 100
```

**Retention organic** — assumes the viewer chose to watch (YouTube, TikTok, Instagram). Penalises videos that front-load nothing and only get good halfway through.

**Retention ad** — assumes a skippable ad context. Early seconds matter much more because the skip button appears at 5s. A video with a weak hook scores far lower here than under organic conditions.

**Key insight:** Gangnam Style scores 84 viral but only 71 as an ad — because the famous chorus doesn't hit until ~50 seconds in. If it ran as a YouTube pre-roll, most people would skip before the brain activates. McDonald's scores 100 on both because the brain peaks at 3.9 seconds.

---

## Setup

### Option A — Docker (recommended, no environment headaches)

**Requirements:** Docker Desktop

```bash
git clone https://github.com/maleksandrowicz/video-emotion-analyzer.git
cd video-emotion-analyzer

# Build the image (~10 min, downloads models on first run)
docker build -t video-emotion-analyzer .

# Analyze a YouTube video
docker run --rm \
  -v $(pwd)/results:/app/results \
  -v $(pwd)/model_cache:/app/model_cache \
  video-emotion-analyzer \
  "https://www.youtube.com/watch?v=9bZkp7q19f0"

# Analyze a local file
docker run --rm \
  -v $(pwd)/results:/app/results \
  -v $(pwd)/model_cache:/app/model_cache \
  -v /path/to/your/video.mp4:/input/video.mp4 \
  video-emotion-analyzer /input/video.mp4

# Use Ollama for suggestions (if Ollama is running on the host)
docker run --rm \
  -v $(pwd)/results:/app/results \
  -v $(pwd)/model_cache:/app/model_cache \
  --add-host=host.docker.internal:host-gateway \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  video-emotion-analyzer "https://..." --model ollama
```

Model weights (~10 GB) download into `./model_cache` on first run. Subsequent runs are instant.

### Option B — Local setup

**Requirements:** Python 3.12, git, ffmpeg, yt-dlp

```bash
git clone https://github.com/maleksandrowicz/video-emotion-analyzer.git
cd video-emotion-analyzer
bash setup.sh
source .venv/bin/activate
```

First run downloads ~10 GB of model weights (TRIBE v2, LLaMA 3.2, V-JEPA2, Wav2Vec-BERT).

---

## Usage

### Analyze a YouTube video

```bash
python run.py "https://www.youtube.com/watch?v=9bZkp7q19f0"
```

### Analyze a local video

```bash
python run.py /path/to/video.mp4
```

### Analyze a still image

```bash
python run.py /path/to/photo.jpg
```

Images are converted to a 5-second video loop before analysis. Supported: JPG, PNG, WebP, BMP, TIFF, GIF.

### Get LLM edit suggestions

Automatically runs after analysis. Use `--model` to choose the LLM:

```bash
# Claude API (requires ANTHROPIC_API_KEY)
python run.py video.mp4 --model claude

# Local Ollama (no API key, runs offline)
python run.py video.mp4 --model ollama
python run.py video.mp4 --model ollama --ollama-model qwen3.5:9b

# Skip suggestions entirely
python run.py video.mp4 --no-suggest
```

Run suggestions separately on already-analyzed videos:

```bash
python suggest.py results/my_video/results.json --model ollama
```

---

## Output

Each video gets its own folder inside `results/`:

```
results/
  gangnam_style/
    video.mp4                    # downloaded video (H.264, QuickTime compatible)
    results.json                 # full emotion timeline + all scores
    results.npy                  # raw brain predictions (20k vertices × timesteps)
    emotion_timeline.png         # per-second emotion curves + bar chart
    brain_mean.png               # brain surface map — average activation over full video
    brain_peak.png               # brain surface map — peak emotional moment
    suggestions.txt              # LLM-generated edit suggestions with timestamps
```

### results.json structure

```json
{
  "video": "results/gangnam_style/video.mp4",
  "n_timesteps": 586,
  "duration_sec": 252.17,
  "tr_sec": 0.4303,
  "timeline": {
    "emotional_salience": [0.12, 0.34, ...],  // ReLU Z per timestep
    "reward_valence":     [0.00, 0.01, ...],
    "attention_acc":      [0.08, 0.21, ...],
    "social_faces":       [0.45, 0.67, ...],
    "empathy_insula":     [0.19, 0.22, ...]
  },
  "scores": {
    "per_roi": { "emotional_salience": 0.13, ... },
    "peak_per_sec": [0.45, 0.67, ...],          // max across dims per second
    "peak_timestep": 463,                        // index of peak moment
    "virality_proxy": 84.4,
    "label": "VIRAL",
    "hook_score": 31.8,
    "retention_virality_organic": 78.9,
    "retention_virality_ad": 71.8
  }
}
```

---

## Speed

Analysis time on Apple M3 Pro (CPU only, no GPU):

| Stage | Time per minute of video |
|-------|--------------------------|
| Speech transcription (WhisperX) | ~30s |
| Text embeddings (LLaMA 3.2) | ~4 min |
| Audio embeddings (Wav2Vec-BERT) | ~30s |
| Video embeddings (V-JEPA2) | **~25 min** |
| Brain forward pass | ~5s |

V-JEPA2 dominates. Features are cached after first run — re-analyzing or re-scoring from a `.npy` file is instant.

**With GPU:** V-JEPA2 runs in ~2 min/min of video on a modern NVIDIA GPU. The Docker image supports CUDA — mount your GPU with `--gpus all`.

---

## Project Structure

```
video-emotion-analyzer/
  run.py          # entry point — URL, local file, or image
  analyze.py      # TRIBE v2 inference + ROI extraction + scoring
  report.py       # plots + terminal summary
  suggest.py      # LLM edit suggestions (Claude or Ollama)
  setup.sh        # local environment setup script
  Dockerfile      # containerized setup
  tribev2_repo/   # cloned Meta TRIBE v2 source (after setup)
  model_cache/    # downloaded model weights (after first run)
  results/        # one folder per analyzed video
  examples/       # example output images
```

---

## How the Brain Regions Were Chosen

The amygdala — the brain's primary emotion center — is a **subcortical** structure and not visible on the cortical surface atlas TRIBE v2 uses. The regions here are its best cortical proxies:

| What we wanted | Why we can't use it directly | Cortical proxy used |
|---------------|------------------------------|---------------------|
| Amygdala (fear/arousal) | Subcortical | Temporal pole + fusiform (emotional salience) |
| Nucleus accumbens (reward) | Subcortical | Medial prefrontal + suborbital sulcus (reward/valence) |
| Basal ganglia (motivation) | Subcortical | ACC (attention/engagement) |
| Mirror neurons (social) | Distributed network | Fusiform face area + STS (social/faces) |
| Gut feeling | Subcortical island | Long/short insular gyri (empathy/insula) |

These mappings follow the Destrieux surface parcellation (74 regions per hemisphere on fsaverage5).

---

## Virality Formula in Detail

```
# Per-timestep: take the emotion dimension with highest Z-score
peak_z[t] = max(Z_salience[t], Z_reward[t], Z_attention[t], Z_social[t], Z_insula[t])

# Average over the whole video
virality_z = mean(peak_z)

# Social multiplier: face-heavy content shares more
# E[ReLU(N(0,1))] = 0.40 is the neutral baseline
social_relu = mean(ReLU(Z_social))
social_mult = max(0.5, sqrt(social_relu / 0.40))
  # 0.5× floor so face-free content isn't zeroed out
  # sqrt so the boost is gentle, not exponential

# Scale to 0–100, ceiling at Z=1.0 (strong fMRI activation)
virality = clamp(virality_z × social_mult × 100, 0, 100)
```

**Why ReLU, not sigmoid?**
Sigmoid maps everything to [0.27–0.73], making all videos look similar. ReLU clips at zero and scales linearly above baseline — boring content flatlines at 0, viral content shows peaks proportional to actual neural activation.

---

## Limitations

- **Not trained on virality data.** TRIBE v2 predicts neural responses to video, not social media engagement. The virality score is a neuroscience-based heuristic — it correlates with sharing through known mechanisms (emotional arousal → sharing motivation) but is not a direct predictor.
- **fMRI averages.** TRIBE v2 was trained on group-average fMRI responses. Individual variation in emotional response is real and not captured.
- **Cortical surface only.** Subcortical structures (amygdala, hippocampus, nucleus accumbens) are not directly modelled — only their cortical proxies.
- **CPU-only on Apple Silicon.** MPS (Metal) is not currently supported by the TRIBE v2 pydantic config. Analysis is CPU-bound on Mac.

---

## Credits

- [TRIBE v2](https://ai.meta.com/blog/tribe-v2-brain-predictive-foundation-model/) — Meta AI (fMRI brain encoding model)
- [Destrieux surface atlas](https://nilearn.github.io) — via Nilearn
- [WhisperX](https://github.com/m-bain/whisperX) — speech transcription
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) — video download
- [Anthropic Claude](https://anthropic.com) / [Ollama](https://ollama.ai) — LLM edit suggestions
