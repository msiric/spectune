# Sonic Architecture — Technical Deep Dive

## Last Updated: 2026-03-24

---

## The Data Layer (Pre-Computed, Loaded at Startup)

**Three data files loaded into RAM on boot:**

```
manifest.json (3.8MB) → Library object
    11,344 tracks with metadata: artist, album, filename, file path
    Each track gets an integer ID (0-11,343) — its position in the manifest
    Text search index built from normalized artist + title strings

musicnn_embeddings.npz (13MB) → Primary embedding matrix
    11,291 tracks × 200 dimensions (float32)
    ~8.8MB in RAM after L2 normalization
    Keys are track_id strings (relative file paths)
    53 tracks skipped (failed during embedding extraction)

clap_embeddings.npz (26MB) → Secondary embedding matrix
    11,261 tracks × 512 dimensions (float32)
    ~23MB in RAM after L2 normalization
    Aligned to the same track_id order as primary at load time
    Tracks missing from CLAP get zero vectors (ignored during consensus)
```

**Coming soon — audio_features.npz (~1MB):**
```
11,291 tracks × 5 dimensions (float32)
    [0] tempo (BPM)
    [1] rms_mean (energy level)
    [2] rms_std (dynamic range)
    [3] spectral_centroid (brightness — high = bright/trebly, low = dark/bassy)
    [4] spectral_bandwidth (frequency spread)
```

**Total RAM footprint: ~35MB.** The entire search engine fits in a rounding error
of the N100's 16GB.

---

## The Search Pipeline (What Happens When You Click a Track)

Tracing a query for "Ramones — Blitzkrieg Bop" through every stage.

### Stage 0: Cosine Similarity Against Entire Library

```python
sims = self.embeddings @ self.embeddings[query_idx]  # (11291,) vector
```

One matrix-vector multiply. 11,291 dot products of 200-dim vectors. Takes <1ms.
The result is a similarity score for every track in the library against the query.
This is the raw MusiCNN signal — "how similar does this model think each track is?"

The scores for Ramones cluster in 0.93-0.98 (very similar within genre). The library
mean might be 0.30. This is why raw cosine percentages are meaningless to display —
the interesting range is a 0.05-wide band near the top.

### Stage 1: Over-Fetch Top 150 Candidates

```python
top_indices = np.argpartition(sims, -150)[-150:]  # O(n), not O(n log n)
```

We don't just take the top 10 — we take 150 because the later stages (dedup, artist
filtering) will remove many. `argpartition` is used instead of `argsort` because it
finds the top-K in linear time without sorting the entire array.

After this stage for Ramones: the 150 candidates include ~30 Ramones tracks, ~20
other punk tracks, ~15 garage rock tracks, and a long tail of loosely related rock/pop.

### Stage 2: Near-Duplicate Removal

```python
for each candidate (in score order):
    compute cosine between candidate and ALL previously kept tracks
    if max_cosine > 0.97: skip (it's a duplicate recording)
    else: keep
```

This catches the same song appearing across albums. "Blitzkrieg Bop" exists on
the original 1976 album AND on "Hey Ho Let's Go: Greatest Hits." Their MusiCNN
embeddings have cosine ~0.988 (nearly identical audio → nearly identical embedding).
The duplicate gets removed.

Why 0.97 threshold: at this cosine level in MusiCNN's space, two tracks are
sonically indistinguishable. Different songs by the same artist typically score
0.93-0.96. Different arrangements of the same song score 0.95-0.97. Same recording,
different mastering: >0.97.

Computational cost: for 150 candidates, this is at most 150 × 150 = 22,500 dot
products of 200-dim vectors. Under 0.1ms.

### Stage 3: CLAP Consensus Boost

This is the multi-model signal. MusiCNN and CLAP have zero top-5 overlap — they
measure completely different things:

- **MusiCNN:** CNN on mel spectrograms, trained for genre/tag classification.
  Captures timbral texture, instrumentation patterns, rhythmic structure.
  "This has distorted guitars, fast drums, and shouted vocals → punk."
- **CLAP:** Transformer, trained on audio-text contrastive pairs. Captures
  acoustic texture, recording characteristics, broad sonic properties.
  "This sounds like a raw late-70s analog recording with compressed dynamics."

```python
# Compute CLAP's view of this query
sec_sims = self._secondary_embeddings @ self._secondary_embeddings[query_idx]
sec_top_50 = set(top 50 indices by CLAP similarity)

# Boost MusiCNN candidates that CLAP also likes
for each candidate in kept list:
    if candidate_index in sec_top_50:
        score += 0.015  # additive boost
        mark as consensus
```

The boost of 0.015 is calibrated against MusiCNN's typical score spread in the
top-150 (~0.05 range). It's enough to move a consensus track up 2-4 positions
but not enough to promote a genuinely bad MusiCNN match to the top.

For Ramones → "Sex Pistols — Bodies": MusiCNN ranks it around #5 (both punk,
similar instrumentation). CLAP independently ranks it in its top-50 (similar
recording era, similar raw production). Both models agree → consensus → boosted to #2.

For Ramones → "Wire — Brazil": MusiCNN ranks it #3 (post-punk, similar energy).
CLAP does NOT have it in its top-50 (Wire's production style is very different
from Ramones). No consensus → stays where MusiCNN put it.

### Stage 4: Feature Mismatch Penalty (Activating when extraction completes)

This is the "right genre, wrong song" fix. MusiCNN says two tracks are both blues,
but one is a 60 BPM slow ballad and the other is 140 BPM uptempo shuffle. A human
would never call these similar.

```python
penalty = weighted sum of:
    tempo mismatch   (weight 0.40): how different are the BPMs?
                                     handles half/double time (60≈120≈240)
                                     tolerance: ±40% before penalty kicks in
    energy mismatch  (weight 0.35): how different are the loudness levels?
                                     log-scale comparison (human hearing is logarithmic)
                                     tolerance: 1.5x difference before penalty
    brightness mismatch (weight 0.25): how different is the spectral centroid?
                                     high centroid = bright/trebly (cymbals, high vocals)
                                     low centroid = dark/bassy (bass-heavy, muffled)
                                     tolerance: 1x log-ratio before penalty

adjusted_score = raw_score × (1.0 - 0.25 × penalty)
```

The maximum penalty reduces a score by 25%. This is a soft penalty — it demotes
mismatches rather than removing them entirely. A track that MusiCNN thinks is
highly similar but has wildly different tempo gets pushed down 5-10 positions,
letting better-matched tracks rise.

Example: if the query is Howlin' Wolf "Moanin' At Midnight" (slow, dark, low-energy
Delta blues) and MusiCNN returns Buddy Guy "Stone Crazy" (fast, bright, high-energy
Chicago blues), the feature penalty detects:
- Tempo: 70 BPM vs 130 BPM → large penalty
- Energy: low vs high → moderate penalty
- Brightness: similar (both guitar-driven) → no penalty
- Total penalty: ~0.6 → score reduced by 15% → drops several positions

### Stage 5: Artist Exclusion (Optional Toggle)

When the user clicks "Hide same artist":

```python
# Substring matching — "Ben Webster" matches "Ben Webster, Oscar Peterson"
is_same = query_artist_lower in candidate_artist.lower()
          or candidate_artist.lower() in query_artist_lower
if is_same: exclude
```

When not toggled, all artists appear naturally. This is a user choice, not a
forced filter.

### Stage 6: Consensus to Top + Position-Based Tiers

```python
# Split results: consensus tracks first, then non-consensus
final = consensus_tracks + other_tracks  # preserving score order within each group

# Assign tiers by final position
rank 0-2:  "strong"  (green badge)
rank 3-6:  "good"    (yellow badge)
rank 7-9:  "weak"    (gray "Similar" badge)

# Consensus tracks also get a blue dot (independent of tier)
```

The consensus-to-top sort is the final ranking decision. The logic: if both
MusiCNN (timbre/genre expert) AND CLAP (acoustic texture expert) independently
found a track similar, that's our highest-confidence signal. These go first.

### Stage 7: Percentile Computation

```python
percentile = (number of tracks with lower similarity) / (total tracks - 1) × 100
```

This uses the full similarity vector from Stage 0. A percentile of 99.9 means
"this track is more similar to your query than 99.9% of the entire library."
Currently in the API response but not displayed in the UI (tier labels replaced it).

---

## The Audio Pipeline

When the user clicks play:

```
Browser <audio> element → GET /api/stream/{track_id}
    → FastAPI resolves track_id to file path (/music/Artist/Album/Song.flac)
    → FFmpeg subprocess spawned:
        ffmpeg -i Song.flac -vn -c:a libopus -b:a 128k -f ogg pipe:1
    → Opus audio chunks piped to HTTP StreamingResponse
    → Browser decodes Opus, plays through speakers
```

No temp files. FFmpeg reads the FLAC, transcodes to Opus at 128kbps, and pipes
directly to the HTTP response. The browser gets a continuous stream. Playback
starts within 1-2 seconds as the first chunks arrive.

---

## The Web UI Flow

```
User types in search box
    → HTMX sends GET /partials/autocomplete?q=ramones (200ms debounce)
    → Server runs substring search on normalized artist+title index
    → Returns HTML partial with matching tracks

User clicks a result
    → HTMX sends GET /partials/similar/{track_id}
    → Server runs the full 6-stage pipeline (<5ms total)
    → Returns HTML partial with query card + 10 result cards
    → JS shows progress bar during request, dims current results
    → On response: new results swap in, progress bar hides

User clicks "Find similar →" on a result
    → Same flow, new track_id, search input updates
    → Chain navigation through the similarity graph
```

Everything is server-rendered HTML partials swapped by HTMX. Zero JavaScript
state management, zero frontend build step, zero npm.

---

## The Docker Container

```
python:3.12-slim + ffmpeg
    ├── sonic/ (Python package, ~530 lines)
    ├── data/embeddings/
    │   ├── musicnn_embeddings.npz (13MB, baked in)
    │   ├── clap_embeddings.npz (26MB, baked in)
    │   └── manifest.json (3.8MB, baked in)
    ├── volume mount: /music → /mnt/media/music/MUSIC (read-only FLACs)
    └── volume mount: features/ → audio_features.npz (when available)
```

One process, one container, ~60MB RAM at runtime. Starts in 5 seconds. Answers
queries in <5ms. Transcodes audio on the fly. No external dependencies (no
database, no cache, no vector DB, no message queue).

---

## What Changes When Features Arrive

The audio_features.npz file completes in ~1.5 hours. On container restart:

1. `app.py` detects the file exists → calls `engine.load_features()`
2. Feature matrix (11,291 × 5) loaded into RAM (~225KB)
3. Every subsequent search automatically includes Stage 4 (feature penalty)
4. No code changes, no config changes — it just activates

The penalty catches the "right genre, wrong energy" mismatches that are currently
the main remaining quality issue. Tracks with wildly different tempo, energy, or
brightness get demoted. Tracks with matching audio properties hold their position
or rise.
