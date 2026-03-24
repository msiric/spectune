"""Audio streaming via FFmpeg transcoding."""

import asyncio
import logging
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import StreamingResponse

log = logging.getLogger(__name__)

_CODEC_MAP = {
    "opus": {"format": "ogg", "codec": "libopus", "mime": "audio/ogg"},
    "mp3": {"format": "mp3", "codec": "libmp3lame", "mime": "audio/mpeg"},
}


async def stream_track(
    track_path: Path,
    output_format: str = "opus",
    bitrate: str = "128k",
) -> StreamingResponse:
    """Transcode a FLAC/MP3 file to a streamable format via FFmpeg.

    No temp files — pipes FFmpeg stdout directly to the HTTP response.
    """
    if not track_path.is_file():
        raise HTTPException(404, f"Track file not found: {track_path.name}")

    codec = _CODEC_MAP.get(output_format)
    if not codec:
        raise HTTPException(400, f"Unsupported format: {output_format}")

    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-v", "error",
        "-i", str(track_path),
        "-vn",
        "-c:a", codec["codec"],
        "-b:a", bitrate,
        "-f", codec["format"],
        "pipe:1",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    async def _generate():
        try:
            while True:
                chunk = await proc.stdout.read(65536)
                if not chunk:
                    break
                yield chunk
        finally:
            if proc.returncode is None:
                proc.kill()
            await proc.wait()

    return StreamingResponse(
        _generate(),
        media_type=codec["mime"],
        headers={"Cache-Control": "no-store"},
    )
