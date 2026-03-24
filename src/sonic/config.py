"""Application settings. All configuration flows through here."""

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Settings loaded from environment variables with sensible defaults."""

    # Paths
    music_root: Path = Path("/music")
    embeddings_dir: Path = Path("data/embeddings")
    manifest_path: Path = Path("data/embeddings/manifest.json")

    # Models (primary = EffNet, secondary models for RRF fusion)
    primary_model: str = "effnet"
    primary_embeddings_file: str = "effnet_embeddings.npz"
    secondary_models: str = "musicnn:musicnn_embeddings.npz,clap:clap_embeddings.npz"

    # Handcrafted audio features for mismatch filtering (optional)
    features_file: str = "audio_features.npz"

    # RRF parameters
    rrf_top_n: int = 50  # candidates per model before merge

    # Feature penalty
    feature_penalty_weight: float = 0.25

    # Search defaults
    default_result_limit: int = 10
    max_result_limit: int = 50

    # Post-processing
    dedup_threshold: float = 0.97

    # Audio streaming
    stream_format: str = "opus"
    stream_bitrate: str = "128k"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    root_path: str = ""

    model_config = {"env_prefix": "SONIC_"}

    def get_secondary_models(self) -> list[tuple[str, str]]:
        """Parse secondary_models string into [(name, filename), ...]."""
        if not self.secondary_models:
            return []
        result = []
        for entry in self.secondary_models.split(","):
            entry = entry.strip()
            if ":" in entry:
                name, filename = entry.split(":", 1)
                result.append((name.strip(), filename.strip()))
        return result
