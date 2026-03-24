"""Generate audio embeddings for a music library.

Supports three models:
  - effnet: Discogs-EffNet (1280-dim) — artist/style similarity
  - musicnn: MSD-MusiCNN (200-dim) — genre/tag classification
  - clap: LAION-CLAP (512-dim) — audio-text semantic alignment

Usage:
    python scripts/embed.py --model effnet --music-dir /path/to/music --output data/embeddings/effnet_embeddings.npz
    python scripts/embed.py --model musicnn --music-dir /path/to/music --output data/embeddings/musicnn_embeddings.npz
    python scripts/embed.py --model clap --music-dir /path/to/music --output data/embeddings/clap_embeddings.npz
"""

import argparse
import gc
import json
import logging
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("embed")

SUPPORTED_EXTENSIONS = {".flac", ".mp3", ".wav", ".ogg", ".m4a", ".aac", ".wma"}

MODEL_URLS = {
    "effnet": "https://essentia.upf.edu/models/music-style-classification/discogs-effnet/discogs-effnet-bs64-1.pb",
    "musicnn": "https://essentia.upf.edu/models/feature-extractors/musicnn/msd-musicnn-1.pb",
}


def discover_tracks(music_dir: Path) -> list[dict]:
    """Recursively find all audio files and build track metadata."""
    tracks = []
    for path in sorted(music_dir.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        rel = path.relative_to(music_dir)
        parts = rel.parts
        artist = parts[0] if len(parts) >= 3 else "Unknown"
        album = parts[1] if len(parts) >= 3 else "Unknown"
        tracks.append({
            "track_id": str(rel),
            "path": str(path),
            "artist": artist,
            "album": album,
            "filename": path.name,
        })
    log.info("Discovered %d tracks in %s", len(tracks), music_dir)
    return tracks


def load_audio(path: str, sr: int, duration: float = 30.0, skip: float = 10.0):
    """Load audio, skip intro, limit duration."""
    from essentia.standard import MonoLoader
    audio = MonoLoader(filename=path, sampleRate=sr)()
    skip_samples = min(int(skip * sr), max(0, len(audio) - int(duration * sr)))
    audio = audio[skip_samples:skip_samples + int(duration * sr)]
    return audio


def embed_effnet(tracks: list[dict], output_path: Path, checkpoint_path: Path):
    """Generate Discogs-EffNet embeddings."""
    from essentia.standard import TensorflowPredictEffnetDiscogs

    model_path = _ensure_model("effnet")
    model = TensorflowPredictEffnetDiscogs(
        graphFilename=str(model_path), output="PartitionedCall:1",
    )
    _run_pipeline(tracks, output_path, checkpoint_path, model, sr=16000, name="effnet")


def embed_musicnn(tracks: list[dict], output_path: Path, checkpoint_path: Path):
    """Generate MSD-MusiCNN embeddings."""
    from essentia.standard import TensorflowPredictMusiCNN

    model_path = _ensure_model("musicnn")
    model = TensorflowPredictMusiCNN(
        graphFilename=str(model_path), output="model/dense/BiasAdd",
    )
    _run_pipeline(tracks, output_path, checkpoint_path, model, sr=16000, name="musicnn")


def embed_clap(tracks: list[dict], output_path: Path, checkpoint_path: Path):
    """Generate LAION-CLAP embeddings."""
    from laion_clap import CLAP_Module
    import torch

    model = CLAP_Module(enable_fusion=True, amodel="HTSAT-tiny")
    model.load_ckpt(model_id=3)
    model.eval()

    done, embeddings = _load_checkpoint(checkpoint_path, output_path)
    remaining = [t for t in tracks if t["track_id"] not in done]
    log.info("CLAP: %d done, %d remaining", len(done), len(remaining))

    t_start = time.time()
    processed = failed = 0

    for i, track in enumerate(remaining):
        try:
            import torchaudio
            wav, orig_sr = torchaudio.load(track["path"])
            if orig_sr != 48000:
                wav = torchaudio.functional.resample(wav, orig_sr, 48000)
            wav = wav.mean(dim=0)
            # Skip intro, limit duration
            skip = min(int(10 * 48000), max(0, len(wav) - int(30 * 48000)))
            wav = wav[skip:skip + 30 * 48000]
            if len(wav) < 48000 * 3:
                failed += 1
                done.add(track["track_id"])
                continue

            with torch.no_grad():
                emb = model.get_audio_embedding_from_data(
                    x=wav.unsqueeze(0).unsqueeze(0), use_tensor=True,
                )
            emb = emb.squeeze().cpu().numpy()
            if emb.shape == (512,) and not np.isnan(emb).any():
                embeddings[track["track_id"]] = emb
                processed += 1
            else:
                failed += 1
        except Exception as e:
            log.warning("Failed %s: %s", track["track_id"], e)
            failed += 1

        done.add(track["track_id"])
        if (i + 1) % 10 == 0:
            _save_checkpoint(checkpoint_path, done, output_path, embeddings)
            gc.collect()
        if (i + 1) % 50 == 0 or i == 0:
            _log_progress(i + 1, len(remaining), t_start, failed)

    _save_checkpoint(checkpoint_path, done, output_path, embeddings)
    log.info("CLAP DONE: %d embedded, %d failed", processed, failed)


def _run_pipeline(tracks, output_path, checkpoint_path, model, sr, name):
    """Common embedding loop for Essentia models."""
    done, embeddings = _load_checkpoint(checkpoint_path, output_path)
    remaining = [t for t in tracks if t["track_id"] not in done]
    log.info("%s: %d done, %d remaining", name, len(done), len(remaining))

    t_start = time.time()
    processed = failed = 0

    for i, track in enumerate(remaining):
        try:
            audio = load_audio(track["path"], sr=sr)
            if len(audio) < sr * 3:
                failed += 1
                done.add(track["track_id"])
                continue
            patch_embs = model(audio)
            emb = patch_embs.mean(axis=0)
            if not np.isnan(emb).any() and emb.shape[0] > 0:
                embeddings[track["track_id"]] = emb
                processed += 1
            else:
                failed += 1
        except Exception as e:
            log.warning("Failed %s: %s", track["track_id"], e)
            failed += 1

        done.add(track["track_id"])
        if (i + 1) % 50 == 0:
            _save_checkpoint(checkpoint_path, done, output_path, embeddings)
            gc.collect()
        if (i + 1) % 100 == 0 or i == 0:
            _log_progress(i + 1, len(remaining), t_start, failed)

    _save_checkpoint(checkpoint_path, done, output_path, embeddings)
    log.info("%s DONE: %d embedded, %d failed", name, processed, failed)


def _ensure_model(name: str) -> Path:
    """Download model if not cached."""
    cache_dir = Path("data/models")
    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = MODEL_URLS[name].split("/")[-1]
    path = cache_dir / filename
    if not path.exists():
        log.info("Downloading %s model...", name)
        urllib.request.urlretrieve(MODEL_URLS[name], str(path))
        log.info("Downloaded to %s", path)
    return path


def _load_checkpoint(checkpoint_path, embeddings_path):
    done = set()
    embeddings = {}
    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            done = set(json.load(f))
    if embeddings_path.exists():
        data = np.load(embeddings_path, allow_pickle=True)
        embeddings = dict(data.items())
    return done, embeddings


def _save_checkpoint(checkpoint_path, done, embeddings_path, embeddings):
    with open(checkpoint_path, "w") as f:
        json.dump(sorted(done), f)
    tmp = embeddings_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **embeddings)
    tmp.rename(embeddings_path)


def _log_progress(current, total, t_start, failed):
    elapsed = time.time() - t_start
    rate = current / elapsed if elapsed > 0 else 0
    eta = (total - current) / rate if rate > 0 else 0
    log.info(
        "Progress: %d/%d (%.0f%%) | %.1f/s | ETA: %.0fmin | Failed: %d",
        current, total, current / total * 100, rate, eta / 60, failed,
    )


def main():
    parser = argparse.ArgumentParser(description="Generate audio embeddings")
    parser.add_argument("--model", required=True, choices=["effnet", "musicnn", "clap"])
    parser.add_argument("--music-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=None,
                        help="Save/load track manifest (auto-generated if not provided)")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output.with_suffix(".checkpoint.json")

    # Discover or load tracks
    manifest_path = args.manifest or args.output.parent / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            tracks = json.load(f)
        log.info("Loaded manifest: %d tracks", len(tracks))
    else:
        tracks = discover_tracks(args.music_dir)
        with open(manifest_path, "w") as f:
            json.dump(tracks, f, indent=2)
        log.info("Saved manifest: %s", manifest_path)

    if args.model == "effnet":
        embed_effnet(tracks, args.output, checkpoint_path)
    elif args.model == "musicnn":
        embed_musicnn(tracks, args.output, checkpoint_path)
    elif args.model == "clap":
        embed_clap(tracks, args.output, checkpoint_path)


if __name__ == "__main__":
    main()
