# platinum

End-to-end orchestrated AI media-production pipeline that composes Claude, Flux.1, Wan 2.2, and Chatterbox-Turbo to transform public-domain literature into cinematic short films (3–15 min) with checkpoint-resume, three human gates, and automated quality validation.

**Live demo:** [CONFIRM] · **Walkthrough:** [CONFIRM]

## Problem

Broadcast-quality short films require orchestrating many specialized models (text→script, script→keyframes, keyframes→video, narration, voice synthesis, SFX, subtitles, color-grading) while maintaining visual coherence across scenes, controlling cost through efficient GPU scheduling, and preserving the ability to pause and resume days later. Manual orchestration is error-prone and loses context on restart.

## What it does

- **Fetches stories** from Project Gutenberg and Wikisource via source adapters; filters by length and quality criteria per track
- **Adapts text into cinematic narration** via Claude Sonnet 4.5 with prompt caching (cost optimization); produces story metadata including visual themes, tone, and character arcs
- **Generates visual context** (scene breakdown, character references, pose/depth maps) via intermediate Claude calls and MediaPipe skeleton extraction
- **Synthesizes keyframes** via Flux.1 Dev with IP-Adapter FaceID and ControlNet Depth; runs aesthetic scoring (LAION v2) and anatomy validation; generates ~3 candidates per scene before human review
- **Produces video clips** from keyframes via Wan 2.2 I2V (14B, 1280×720×77f@30fps, ~60 min/scene on RTX 4090); validates motion magnitude and black-frame tolerance
- **Upscales to 1080p** via RealESRGAN; synthesizes narrator voice via Chatterbox-Turbo from a LibriVox reference sample
- **Assembles the film** with FFmpeg: per-clip audio normalization, music (sidechain ducking), SFX, Whisper subtitles, master LUT color grade, and metadata
- **Enforces three human gates**: story curation (reject low-fit), keyframe approval (select best per scene), final review (sign-off on complete film)

## Stack

**Orchestration & persistence:**
Python 3.11, Typer CLI, SQLAlchemy 2 + aiosqlite, Alembic migrations, JSON story documents with atomic checkpoints

**AI & media:**
- Claude Sonnet 4.5 (Anthropic SDK) with prompt caching
- Flux.1 Dev via ComfyUI (IP-Adapter FaceID, ControlNet Depth)
- Wan 2.2 I2V (14B) on vast.ai RTX 4090 via SSH + HTTP polling
- Chatterbox-Turbo (voice cloning), Whisper (subtitles), RealESRGAN (upscale)
- LAION Aesthetics v2, CLIP, MediaPipe (skeleton extraction)

**Review & assembly:**
Flask review UIs, FFmpeg (encoding, audio mixing), OpenCV (frame analysis)

**External:**
Project Gutenberg API, vast.ai cloud GPU provisioning, YouTube Data API v3

## Architecture

A 21-stage immutable pipeline where each story flows through fetch → curate → adapt → scene-breakdown → visual-context → keyframe-gen → keyframe-review → video-gen → upscale → voice → music → sfx → subtitles → assembly → color-grade → final-review → thumbnail → publish. Each stage:
- **Skips if already complete** (resume on restart)
- **Checkpoints atomically** after each step (story JSON + SQLite projection)
- **Halts on first failure**, preserving state for debugging

GPU-heavy stages (keyframe-gen, video-gen, upscale) run on a long-lived vast.ai RTX 4090 via SSH and ComfyUI HTTP polling (configurable timeout/retry). Orchestration, Flask review UIs, and FFmpeg assembly run locally. Human gates block pipeline progression until manual approval via Flask UI buttons.

## Status

**[CONFIRM]** Only Track 1 (Atmospheric Horror) is slated to ship; 4 additional genre tracks (childrens_fables, folktales_world_myths, scifi_concept, slice_of_life) are configured but not prioritized for initial launch.

**Publish module is currently a stub** — YouTube API dependencies installed; actual upload logic not yet implemented; marked for later phase.

Core pipeline (fetch through final-review) is functional. Quality and integration testing ongoing; [CONFIRM] no end-to-end story→film has shipped at stated quality bar yet.

## Run it

```bash
# Install (Python 3.11+)
pip install -e ".[dev]"

# Provision vast.ai RTX 4090 once
bash scripts/vast_setup.sh

# Acquire narrator voice reference and curated assets (one-time per track)
python scripts/acquire_librivox_voice.py --track atmospheric_horror
python scripts/seed_lut_library.py
python scripts/curate_music_library.py --interactive

# Fetch candidate stories
platinum fetch --track atmospheric_horror --limit 10

# Interactively select which stories to produce
platinum curate

# Run full pipeline (pauses at each human gate)
platinum render <story_id>

# Approve keyframes via Flask gallery
platinum review keyframes <story_id>

# Final sign-off on assembled film
platinum review final <story_id>
```

Async GPU polling is built-in; stages automatically retry on transient failures with exponential backoff. Logs stream to stdout and `data/logs/platinum.log`.

---

**Orchestration engineering notes:**
- Story documents are JSON; every stage outputs deterministic artifacts keyed to scene indices
- StageRun audit log (SQLite) tracks timestamps, status, and error traces for each stage attempt
- ComfyUI workflows are committed to the repo per track; GPU polling is configurable (default 5s interval, 2400 max polls for 60-min timeout)
- Prompt caching on Claude calls saves ~75% on adaptation costs for multi-scene analysis
- No CI/CD in place yet; manual testing on local + cloud instances
