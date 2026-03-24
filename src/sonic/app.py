"""FastAPI application — the entry point for the Sonic similarity engine."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .config import Settings
from .library import Library, load_library
from .models import SimilarResponse, SimilarTrack, StatusResponse, Track
from .search import SimilarityEngine, load_embedding_matrix
from .stream import stream_track

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger(__name__)

settings: Settings = Settings()
library: Library
engine: SimilarityEngine
artist_lookup: dict[str, str]

BASE_DIR = Path(__file__).parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load embeddings and metadata at startup."""
    global library, engine, artist_lookup

    log.info("Starting Sonic v%s", "0.2.0")
    log.info("Music root: %s", settings.music_root)
    log.info("Primary model: %s", settings.primary_model)

    library = load_library(settings.manifest_path, settings.music_root)
    manifest_ids = [t.track_id for t in library.tracks]

    # Load primary model (EffNet)
    primary_path = settings.embeddings_dir / settings.primary_embeddings_file
    primary = load_embedding_matrix(settings.primary_model, primary_path, manifest_ids)
    engine = SimilarityEngine(primary)

    # Load secondary models for RRF fusion
    for name, filename in settings.get_secondary_models():
        path = settings.embeddings_dir / filename
        if path.exists():
            model = load_embedding_matrix(name, path, manifest_ids)
            engine.add_model(model)
        else:
            log.info("Secondary model %s not found at %s — skipped", name, path)

    # Load handcrafted features
    features_path = settings.embeddings_dir / settings.features_file
    if features_path.exists():
        engine.load_features(features_path)
    else:
        log.info("No audio features found at %s — feature filtering disabled", features_path)

    # Artist lookup for exclusion filter
    artist_lookup = {t.track_id: t.artist for t in library.tracks}

    log.info("Ready — %d tracks, %d models", engine.size, len(engine.models))
    yield
    log.info("Shutting down")


def create_app() -> FastAPI:
    """Application factory."""
    app = FastAPI(title="Sonic", version="0.2.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

    def _search(track_id: str, limit: int, exclude_artist: bool = False) -> list:
        """Run the full RRF search pipeline."""
        return engine.search(
            query_track_id=track_id,
            limit=limit,
            rrf_top_n=settings.rrf_top_n,
            dedup_threshold=settings.dedup_threshold,
            exclude_artist=exclude_artist,
            artist_lookup=artist_lookup,
            feature_penalty_weight=settings.feature_penalty_weight,
        )

    # ── API Routes ──────────────────────────────────────────────

    @app.get("/api/status", response_model=StatusResponse)
    async def api_status():
        return StatusResponse(
            status="ok",
            tracks=engine.size,
            model=f"{settings.primary_model}+rrf({len(engine.models)} models)",
            embedding_dim=engine.dim,
        )

    @app.get("/api/songs/search")
    async def api_search_songs(q: str = Query(""), limit: int = Query(20, le=50)):
        results = library.search(q, limit=limit) if len(q) >= 2 else []
        return [_track_to_dict(t) for t in results]

    @app.get("/api/songs/{track_id:int}")
    async def api_get_song(track_id: int):
        track = library.get(track_id)
        if not track:
            return {"error": "Track not found"}, 404
        return _track_to_dict(track)

    @app.get("/api/songs/{track_id:int}/similar", response_model=SimilarResponse)
    async def api_similar(
        track_id: int,
        limit: int = Query(None, le=50),
        exclude_artist: bool = Query(False),
    ):
        track = library.get(track_id)
        if not track:
            return {"error": "Track not found"}, 404

        result_limit = limit or settings.default_result_limit
        results = _search(track.track_id, result_limit, exclude_artist=exclude_artist)

        similar_tracks = []
        for r in results:
            t = library.get_by_track_id(r.track_id)
            if t:
                similar_tracks.append(SimilarTrack(
                    id=t.id,
                    artist=t.artist,
                    album=t.album,
                    title=t.title,
                    similarity=round(r.similarity, 4),
                    percentile=r.percentile,
                    tier=r.tier,
                    consensus=r.consensus,
                ))

        return SimilarResponse(
            query=Track(id=track.id, artist=track.artist, album=track.album, title=track.title),
            results=similar_tracks,
            model=f"{settings.primary_model}+rrf",
        )

    @app.get("/api/stream/{track_id:int}")
    async def api_stream(track_id: int):
        track = library.get(track_id)
        if not track:
            return {"error": "Track not found"}, 404
        return await stream_track(
            Path(track.path),
            output_format=settings.stream_format,
            bitrate=settings.stream_bitrate,
        )

    # ── HTML Routes (HTMX) ─────────────────────────────────────

    def _ctx(extra: dict | None = None) -> dict:
        ctx = {"base": settings.root_path}
        if extra:
            ctx.update(extra)
        return ctx

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request):
        return templates.TemplateResponse(request, "index.html", _ctx())

    @app.get("/partials/autocomplete", response_class=HTMLResponse)
    async def partial_autocomplete(request: Request, q: str = Query("")):
        results = library.search(q, limit=12) if len(q) >= 2 else []
        return templates.TemplateResponse(
            request, "partials/autocomplete.html", _ctx({"results": results}),
        )

    @app.get("/partials/similar/{track_id:int}", response_class=HTMLResponse)
    async def partial_similar(request: Request, track_id: int, exclude_artist: bool = False):
        track = library.get(track_id)
        if not track:
            return HTMLResponse("<p>Track not found</p>", status_code=404)

        results = _search(track.track_id, settings.default_result_limit,
                          exclude_artist=exclude_artist)

        similar = []
        for r in results:
            t = library.get_by_track_id(r.track_id)
            if t:
                similar.append({
                    "track": t,
                    "tier": r.tier,
                    "percentile": r.percentile,
                    "consensus": r.consensus,
                })

        return templates.TemplateResponse(
            request, "partials/similar.html",
            _ctx({"query": track, "results": similar, "exclude_artist": exclude_artist}),
        )

    return app


def _track_to_dict(t) -> dict:
    return {"id": t.id, "artist": t.artist, "album": t.album, "title": t.title}
