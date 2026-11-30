# platinum

A Python pipeline that turns public-domain stories into narrated short films, 3 to 15 minutes long. Claude adapts the text, Flux.1 and Wan 2.2 make the visuals, Chatterbox-Turbo does the narration and FFmpeg puts it all together. Every stage saves a checkpoint, so a run can stop and pick up later, and a person approves the work at three points along the way.

## Why

A short film like this needs a lot of separate models: script writing, keyframes, video, narration, voice, sound effects, subtitles and color grading. The scenes have to look consistent from one to the next, GPU time has to stay cheap, and a run has to survive being paused for days. Doing that by hand is easy to get wrong, and you lose track of where you were after a restart.

## What it does

- **Finds stories** on Project Gutenberg and Wikisource, and filters them by length and fit for each genre track.
- **Adapts the text into narration** with Claude Sonnet 4.5, using prompt caching to keep costs down. It also writes story notes: visual themes, tone and character arcs.
- **Builds visual context** for each scene: a scene breakdown, character references, and pose and depth maps, using Claude plus MediaPipe skeleton extraction.
- **Makes keyframes** with Flux.1 Dev, IP-Adapter FaceID and ControlNet Depth. Each one gets an aesthetic score (LAION v2) and an anatomy check, and about 3 candidates per scene go to human review.
- **Turns keyframes into video** with Wan 2.2 I2V (14B, 1280x720, 77 frames at 30 fps, about 60 minutes per scene on an RTX 4090), then checks the amount of motion and looks for black frames.
- **Upscales to 1080p** with RealESRGAN, and generates the narrator's voice with Chatterbox-Turbo from a LibriVox reference sample.
- **Assembles the film** with FFmpeg: audio levels evened out per clip, music that ducks under the narration, sound effects, Whisper subtitles, a master LUT color grade and metadata.
- **Stops for a person three times:** picking the story, choosing the best keyframe for each scene, and signing off on the finished film.

## Stack

**Orchestration and storage:**
Python 3.11, Typer CLI, SQLAlchemy 2 with aiosqlite, Alembic migrations, and JSON story documents saved with atomic checkpoints

**AI and media:**
- Claude Sonnet 4.5 (Anthropic SDK) with prompt caching
- Flux.1 Dev through ComfyUI (IP-Adapter FaceID, ControlNet Depth)
- Wan 2.2 I2V (14B) on a vast.ai RTX 4090, driven over SSH with HTTP polling
- Chatterbox-Turbo (voice cloning), Whisper (subtitles), RealESRGAN (upscaling)
- LAION Aesthetics v2, CLIP, MediaPipe (skeleton extraction)

**Review and assembly:**
Flask review screens, FFmpeg (encoding and audio mixing), OpenCV (frame analysis)

**External services:**
Project Gutenberg API, vast.ai cloud GPUs, YouTube Data API v3

## How it's built

Each story moves through these stages in order: fetch, curate, adapt, scene breakdown, visual context, keyframe generation, keyframe review, video generation, upscale, voice, music, sound effects, subtitles, assembly, color grade, final review, thumbnail and publish. For every stage, the pipeline:

- **skips it if it's already done**, so a restart picks up where it left off
- **saves a checkpoint** after each step (the story JSON plus a row in SQLite)
- **stops at the first failure** and keeps the state so it can be debugged

The GPU-heavy stages (keyframes, video and upscaling) run on a long-lived vast.ai RTX 4090, driven over SSH with ComfyUI HTTP polling. The timeout and retries are configurable. Everything else runs locally: orchestration, the Flask review screens and the FFmpeg assembly. At each human gate the pipeline waits until someone clicks approve in the Flask UI.

## Status

The core pipeline works from fetch through final review. Quality and integration testing are still going on, and no finished film has been published yet.

Track 1 (atmospheric horror) comes first. Four more genre tracks are configured but aren't a priority yet: children's fables, world folktales and myths, sci-fi concepts, and slice of life.

Publishing is a stub for now. The YouTube API libraries are installed, but the upload code isn't written yet.

## Run it

```bash
# Install (Python 3.11+)
pip install -e ".[dev]"

# Set up the vast.ai RTX 4090 once
bash scripts/vast_setup.sh

# Get the narrator voice reference and curated assets (once per track)
python scripts/acquire_librivox_voice.py --track atmospheric_horror
python scripts/seed_lut_library.py
python scripts/curate_music_library.py --interactive

# Fetch candidate stories
platinum fetch --track atmospheric_horror --limit 10

# Pick which stories to produce
platinum curate

# Run the full pipeline (it pauses at each human gate)
platinum render <story_id>

# Approve keyframes in the Flask gallery
platinum review keyframes <story_id>

# Sign off on the assembled film
platinum review final <story_id>
```

GPU polling runs asynchronously, and stages retry temporary failures with exponential backoff. Logs go to stdout and to `data/logs/platinum.log`.

---

**Notes on the orchestration:**

- Story documents are JSON, and every stage writes predictable output files keyed by scene number.
- A StageRun log in SQLite records the timestamps, status and errors for every stage attempt.
- ComfyUI workflows are committed to the repo for each track. GPU polling is configurable (a 5-second interval by default, up to 2,400 polls for a 60-minute timeout).
- Prompt caching on the Claude calls cuts adaptation costs by about 75% across multi-scene analysis.
- There's no CI/CD yet. Testing is manual, both locally and on the cloud GPU.
