"""Pydantic models for API requests and responses."""

from pydantic import BaseModel


class Track(BaseModel):
    id: int
    artist: str
    album: str
    title: str


class SimilarTrack(Track):
    similarity: float
    percentile: float
    tier: str  # "strong", "good", "weak"
    consensus: int  # 0=single model, 2=dual, 3=triple


class SimilarResponse(BaseModel):
    query: Track
    results: list[SimilarTrack]
    model: str


class StatusResponse(BaseModel):
    status: str
    tracks: int
    model: str
    embedding_dim: int
