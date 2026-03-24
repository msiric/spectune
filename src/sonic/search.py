"""Three-model RRF similarity search with post-processing pipeline.

Pipeline: query 3 models → RRF merge → dedup → feature penalty → artist filter → tiers

Three orthogonal models with zero top-5 overlap:
- EffNet (1280-dim): artist/style similarity from Discogs taxonomy
- MusiCNN (200-dim): genre/tag classification from Million Song Dataset
- CLAP (512-dim): audio-text semantic alignment

RRF (Reciprocal Rank Fusion) merges rank positions, not scores — avoiding the
normalization problems that killed naive score fusion.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

RRF_K = 60  # standard RRF constant


@dataclass(frozen=True)
class SearchResult:
    track_id: str
    similarity: float  # raw cosine from primary model (for percentile)
    percentile: float
    tier: str  # "strong", "good", "weak"
    consensus: int = 0  # 0=single, 2=dual, 3=triple


class EmbeddingMatrix:
    """A single model's pre-normalized embedding matrix."""

    def __init__(self, name: str, embeddings: np.ndarray, track_ids: list[str]):
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.name = name
        self.embeddings = (embeddings / np.clip(norms, 1e-8, None)).astype(np.float32)
        self.track_ids = track_ids
        self._id_to_idx: dict[str, int] = {tid: i for i, tid in enumerate(track_ids)}
        log.info("%s: %d tracks, %d-dim", name, len(track_ids), embeddings.shape[1])

    def get_idx(self, track_id: str) -> int | None:
        return self._id_to_idx.get(track_id)

    def similarities(self, idx: int) -> np.ndarray:
        """Cosine similarity of track at idx against all tracks."""
        sims = self.embeddings @ self.embeddings[idx]
        sims[idx] = -np.inf
        return sims

    def top_n(self, idx: int, n: int) -> list[tuple[int, float]]:
        """Top-N most similar tracks (index, similarity), excluding self."""
        sims = self.similarities(idx)
        top = np.argpartition(sims, -n)[-n:]
        top = top[np.argsort(sims[top])[::-1]]
        return [(int(i), float(sims[i])) for i in top if sims[i] > -np.inf]


class SimilarityEngine:
    """Three-model RRF search engine with post-processing pipeline."""

    def __init__(self, primary: EmbeddingMatrix):
        self.primary = primary
        self.models: list[EmbeddingMatrix] = [primary]
        self._features: np.ndarray | None = None
        self._feature_valid: np.ndarray | None = None

    def add_model(self, model: EmbeddingMatrix):
        """Add a secondary model for RRF fusion."""
        self.models.append(model)
        log.info("RRF model added: %s (%d total)", model.name, len(self.models))

    def load_features(self, features_path: Path):
        """Load handcrafted audio features for mismatch filtering."""
        data = np.load(features_path, allow_pickle=True)
        n_features = None
        feat_matrix = np.zeros((len(self.primary.track_ids), 5), dtype=np.float32)
        valid = np.zeros(len(self.primary.track_ids), dtype=bool)

        loaded = 0
        for tid_key in data.files:
            idx = self.primary.get_idx(tid_key)
            if idx is not None:
                vec = data[tid_key]
                if n_features is None:
                    n_features = len(vec)
                    feat_matrix = np.zeros(
                        (len(self.primary.track_ids), n_features), dtype=np.float32
                    )
                feat_matrix[idx] = vec
                valid[idx] = True
                loaded += 1

        self._features = feat_matrix
        self._feature_valid = valid
        log.info("Audio features loaded: %d/%d tracks", loaded, len(self.primary.track_ids))

    @property
    def dim(self) -> int:
        return self.primary.embeddings.shape[1]

    @property
    def size(self) -> int:
        return len(self.primary.track_ids)

    def search(
        self,
        query_track_id: str,
        limit: int = 10,
        rrf_top_n: int = 50,
        dedup_threshold: float = 0.97,
        exclude_artist: bool = False,
        artist_lookup: dict[str, str] | None = None,
        feature_penalty_weight: float = 0.25,
    ) -> list[SearchResult]:
        """Full RRF search pipeline.

        Stages:
            0. Query all models for their top-N
            1. RRF merge into single ranked list
            2. Near-duplicate removal
            3. Feature mismatch penalty
            4. Artist exclusion (optional)
            5. Tier assignment by position + consensus level
        """
        primary_idx = self.primary.get_idx(query_track_id)
        if primary_idx is None:
            return []

        # ── Stage 0: Get top-N from each model ──────────────────────
        model_rankings: list[list[tuple[int, float]]] = []
        model_top_sets: list[set[int]] = []

        for model in self.models:
            idx = model.get_idx(query_track_id)
            if idx is not None:
                top = model.top_n(idx, rrf_top_n)
                # Map model-local indices to primary indices (via track_id)
                mapped = []
                for model_idx, score in top:
                    tid = model.track_ids[model_idx]
                    pri_idx = self.primary.get_idx(tid)
                    if pri_idx is not None:
                        mapped.append((pri_idx, score))
                model_rankings.append(mapped)
                model_top_sets.append({pri_idx for pri_idx, _ in mapped})
            else:
                model_rankings.append([])
                model_top_sets.append(set())

        # ── Stage 1: RRF merge ──────────────────────────────────────
        rrf_scores: dict[int, float] = {}
        for ranking in model_rankings:
            for rank, (pri_idx, _) in enumerate(ranking):
                rrf_scores[pri_idx] = rrf_scores.get(pri_idx, 0.0) + 1.0 / (RRF_K + rank + 1)

        # Count consensus: how many models have this track in their top-N?
        consensus_counts: dict[int, int] = {}
        for pri_idx in rrf_scores:
            count = sum(1 for top_set in model_top_sets if pri_idx in top_set)
            consensus_counts[pri_idx] = count

        # Sort by RRF score descending
        merged = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        # Over-fetch for filtering headroom
        candidates = merged[:limit * 15]

        # ── Stage 2: Near-duplicate removal ──────────────────────────
        kept = []
        kept_indices = []
        for cand_idx, rrf_score in candidates:
            if kept_indices:
                cand_vec = self.primary.embeddings[cand_idx]
                kept_vecs = self.primary.embeddings[kept_indices]
                if float((kept_vecs @ cand_vec).max()) > dedup_threshold:
                    continue
            kept.append((cand_idx, rrf_score))
            kept_indices.append(cand_idx)

        # ── Stage 3: Feature mismatch penalty ────────────────────────
        if self._features is not None and self._feature_valid is not None:
            if self._feature_valid[primary_idx]:
                query_feats = self._features[primary_idx]
                penalized = []
                for cand_idx, score in kept:
                    if self._feature_valid[cand_idx]:
                        penalty = _feature_penalty(query_feats, self._features[cand_idx])
                        adjusted = score * (1.0 - feature_penalty_weight * penalty)
                    else:
                        adjusted = score
                    penalized.append((cand_idx, adjusted))
                kept = sorted(penalized, key=lambda x: x[1], reverse=True)

        # ── Stage 4: Artist exclusion (optional) ─────────────────────
        if artist_lookup and exclude_artist:
            query_artist = artist_lookup.get(query_track_id, "").lower()
            filtered = []
            for cand_idx, score in kept:
                tid = self.primary.track_ids[cand_idx]
                artist = artist_lookup.get(tid, "").lower()
                is_same = query_artist in artist or artist in query_artist
                if not is_same:
                    filtered.append((cand_idx, score))
            kept = filtered

        # ── Stage 5: Tier + consensus assignment ─────────────────────
        # Compute percentile from primary model similarities
        primary_sims = self.primary.similarities(primary_idx)

        results = []
        for rank, (cand_idx, _) in enumerate(kept[:limit]):
            raw_sim = float(primary_sims[cand_idx])
            percentile = float(np.sum(primary_sims < raw_sim) / (len(primary_sims) - 1) * 100)
            n_consensus = consensus_counts.get(cand_idx, 1)
            tier = _rank_to_tier(rank)
            results.append(SearchResult(
                track_id=self.primary.track_ids[cand_idx],
                similarity=raw_sim,
                percentile=round(percentile, 2),
                tier=tier,
                consensus=n_consensus,
            ))

        return results


def _feature_penalty(query: np.ndarray, candidate: np.ndarray) -> float:
    """Compute mismatch penalty from handcrafted features. Returns 0-1."""
    penalty = 0.0
    weight_sum = 0.0

    # Tempo (index 0)
    t_q, t_c = query[0], candidate[0]
    if t_q > 10 and t_c > 10:
        ratios = [t_c / t_q, (t_c * 2) / t_q, t_c / (t_q * 2)]
        best_ratio = min(ratios, key=lambda r: abs(r - 1.0))
        tempo_diff = abs(best_ratio - 1.0) / 0.4
        penalty += min(tempo_diff, 1.0) * 0.4
        weight_sum += 0.4

    # RMS energy (index 1)
    e_q, e_c = query[1], candidate[1]
    if e_q > 0 and e_c > 0:
        log_q, log_c = np.log1p(e_q), np.log1p(e_c)
        energy_diff = abs(log_q - log_c) / max(log_q, 0.01)
        penalty += min(energy_diff / 1.5, 1.0) * 0.35
        weight_sum += 0.35

    # Spectral centroid (index 3)
    b_q, b_c = query[3], candidate[3]
    if b_q > 0 and b_c > 0:
        log_q, log_c = np.log1p(b_q), np.log1p(b_c)
        bright_diff = abs(log_q - log_c) / max(log_q, 0.01)
        penalty += min(bright_diff / 1.0, 1.0) * 0.25
        weight_sum += 0.25

    return penalty / weight_sum if weight_sum > 0 else 0.0


def _rank_to_tier(rank: int) -> str:
    if rank < 3:
        return "strong"
    if rank < 7:
        return "good"
    return "weak"


def load_embedding_matrix(
    name: str, path: Path, manifest_track_ids: list[str],
) -> EmbeddingMatrix:
    """Load embeddings from .npz and align with manifest track IDs."""
    data = np.load(path, allow_pickle=True)
    available = set(data.files)

    aligned_ids = [tid for tid in manifest_track_ids if tid in available]
    if not aligned_ids:
        raise ValueError(f"No matching track IDs between manifest and {path}")

    sample = data[aligned_ids[0]]
    matrix = np.empty((len(aligned_ids), sample.shape[0]), dtype=np.float32)
    for i, tid in enumerate(aligned_ids):
        matrix[i] = data[tid]

    skipped = len(manifest_track_ids) - len(aligned_ids)
    if skipped:
        log.warning(
            "%s: skipped %d tracks without embeddings (%.1f%%)",
            name, skipped, skipped / len(manifest_track_ids) * 100,
        )

    return EmbeddingMatrix(name, matrix, aligned_ids)
