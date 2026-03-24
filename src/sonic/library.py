"""Track metadata loading and text search."""

import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class TrackMeta:
    id: int
    track_id: str  # relative path — canonical identifier
    artist: str
    album: str
    filename: str
    path: str  # absolute path inside container (e.g., /music/Artist/Album/01 - Song.flac)

    @property
    def title(self) -> str:
        """Filename without extension, cleaned up."""
        return Path(self.filename).stem


@dataclass
class Library:
    """In-memory track metadata store with text search."""

    tracks: list[TrackMeta] = field(default_factory=list)
    _by_id: dict[int, TrackMeta] = field(default_factory=dict, repr=False)
    _by_track_id: dict[str, int] = field(default_factory=dict, repr=False)
    _search_index: list[str] = field(default_factory=list, repr=False)

    def get(self, track_id: int) -> TrackMeta | None:
        return self._by_id.get(track_id)

    def get_by_track_id(self, track_id: str) -> TrackMeta | None:
        idx = self._by_track_id.get(track_id)
        return self._by_id.get(idx) if idx is not None else None

    def search(self, query: str, limit: int = 20) -> list[TrackMeta]:
        """Simple text search on artist + title. Case-insensitive, accent-folded."""
        q = _normalize(query)
        if not q:
            return []
        results = []
        for i, text in enumerate(self._search_index):
            if q in text:
                results.append(self.tracks[i])
                if len(results) >= limit:
                    break
        return results

    @property
    def size(self) -> int:
        return len(self.tracks)


def load_library(manifest_path: Path, music_root: Path) -> Library:
    """Load track metadata from manifest.json."""
    with open(manifest_path) as f:
        raw = json.load(f)

    tracks = []
    by_id = {}
    by_track_id = {}
    search_index = []

    for i, entry in enumerate(raw):
        # Remap Docker path to actual music_root
        rel_path = entry["path"]
        if rel_path.startswith("/music/"):
            rel_path = rel_path[7:]  # strip /music/ prefix
        abs_path = str(music_root / rel_path)

        track = TrackMeta(
            id=i,
            track_id=entry["track_id"],
            artist=entry["artist"],
            album=entry["album"],
            filename=entry["filename"],
            path=abs_path,
        )
        tracks.append(track)
        by_id[i] = track
        by_track_id[entry["track_id"]] = i
        search_index.append(_normalize(f"{track.artist} {track.title}"))

    lib = Library(
        tracks=tracks,
        _by_id=by_id,
        _by_track_id=by_track_id,
        _search_index=search_index,
    )
    log.info("Library loaded: %d tracks, %d artists", lib.size, len({t.artist for t in tracks}))
    return lib


def _normalize(text: str) -> str:
    """Lowercase, strip accents, remove non-alphanumeric for search matching."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
