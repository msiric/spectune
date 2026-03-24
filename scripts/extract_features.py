"""Extract handcrafted audio features for mismatch filtering.

Generates tempo, energy, and spectral features used by Sonic's post-processing
pipeline to penalize "right genre, wrong energy/tempo" mismatches.

Usage:
    python scripts/extract_features.py --music-dir /path/to/music --output data/embeddings/audio_features.npz
"""

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path

import librosa
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("features")

SR = 22050
DURATION = 60.0


def extract_one(audio_path: str) -> np.ndarray | None:
    """Extract features for a single track."""
    try:
        y, _ = librosa.load(audio_path, sr=SR, mono=True, duration=DURATION)
        if len(y) < SR * 3:
            return None

        tempo_raw = librosa.beat.beat_track(y=y, sr=SR)[0]
        tempo = float(np.atleast_1d(tempo_raw)[0])
        rms = librosa.feature.rms(y=y)[0]
        centroid = float(librosa.feature.spectral_centroid(y=y, sr=SR).mean())
        bandwidth = float(librosa.feature.spectral_bandwidth(y=y, sr=SR).mean())

        return np.array([tempo, float(rms.mean()), float(rms.std()), centroid, bandwidth],
                        dtype=np.float32)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Extract audio features")
    parser.add_argument("--music-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    manifest_path = args.manifest or args.output.parent / "manifest.json"
    with open(manifest_path) as f:
        tracks = json.load(f)
    log.info("Tracks: %d", len(tracks))

    results = {}
    failed = 0
    t_start = time.time()

    for i, track in enumerate(tracks):
        src = track["path"]
        features = extract_one(src)
        if features is not None:
            results[track["track_id"]] = features
        else:
            failed += 1

        if (i + 1) % 200 == 0 or (i + 1) == len(tracks):
            elapsed = time.time() - t_start
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (len(tracks) - (i + 1)) / rate if rate > 0 else 0
            log.info("Progress: %d/%d (%.0f%%) | %.1f/s | ETA: %.0fmin | Failed: %d",
                     i + 1, len(tracks), (i + 1) / len(tracks) * 100, rate, eta / 60, failed)
        gc.collect()

    np.savez_compressed(args.output, **results)
    log.info("DONE: %d extracted, %d failed", len(results), failed)


if __name__ == "__main__":
    main()
