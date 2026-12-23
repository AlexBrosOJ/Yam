"""Opt-in audio library. No monitoring database, inference or retention jobs."""
import fcntl
import hashlib
import io
import json
import os
import secrets
import shutil
import tempfile
import wave
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

router = APIRouter(prefix="/dataset", tags=["dataset"])
ROOT = Path(os.getenv("DATASET_PATH", "training_audio"))
LIMIT = 15_000_000_000
RESERVE = 2_000_000_000
MAX_BODY = 3_100_000
Platform = Literal["iOS", "Android"]
Category = Literal["cough", "speech", "laughter", "sneeze", "throat", "music",
                   "tv", "street", "home", "silence", "other"]


@contextmanager
def locked():
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (ROOT / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for folder in ROOT.glob(".incoming-*"):
            if folder.is_dir() and not folder.is_symlink():
                shutil.rmtree(folder)
        yield


def inventory():
    used, files = 0, []
    for directory, _, names in os.walk(ROOT, onerror=raise_io):
        folder = Path(directory)
        used += max(4096, folder.stat().st_blocks * 512)
        for name in names:
            path = folder / name
            info = path.lstat()
            used += max(info.st_size, info.st_blocks * 512)
            if name in ("audio.wav", "label.json") and not path.is_symlink():
                files.append(path)
    return used, files


def raise_io(error):
    raise error


def store(data, platform, category, participant, clip):
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            rate, frames = wav.getframerate(), wav.getnframes()
            if (wav.getnchannels() != 1 or wav.getsampwidth() != 2 or
                    not 8000 <= rate <= 48000 or not rate <= frames <= 30 * rate
                    or len(wav.readframes(frames)) != 2 * frames):
                raise ValueError
    except (wave.Error, EOFError, ValueError, OverflowError):
        raise HTTPException(422, "Expected 1–30 s mono PCM16 WAV, 8–48 kHz")

    group = "cough" if category == "cough" else "non_cough"
    dest = ROOT / platform / group / str(clip)
    label = dict(platform=platform, category=category, participant=str(participant),
                 clip=str(clip), consent="v1", verified=False, sample_rate=rate,
                 frames=frames, sha256=hashlib.sha256(data).hexdigest())
    try:
        with locked():
            if dest.exists():
                existing = json.loads((dest / "label.json").read_text())
                if all(existing.get(k) == v for k, v in label.items()):
                    return {"id": str(clip), "duplicate": True}
                raise HTTPException(409, "Clip ID conflict")
            used, _ = inventory()
            # Reserve space before writing for both files and directory entries.
            required = len(data) + 65536
            if used + required > LIMIT or shutil.disk_usage(ROOT).free < RESERVE + required:
                raise HTTPException(507, "Dataset storage full")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=ROOT, prefix=".incoming-") as tmp:
                stage = Path(tmp)
                (stage / "audio.wav").write_bytes(data)
                label["received_utc"] = datetime.now(timezone.utc).isoformat()
                (stage / "label.json").write_text(json.dumps(label))
                # Include directory entries, metadata and filesystem block rounding.
                if inventory()[0] > LIMIT:
                    raise HTTPException(507, "Dataset storage full")
                stage.rename(dest)
    except OSError as exc:
        raise HTTPException(507, "Dataset storage unavailable") from exc
    return {"id": str(clip), "duplicate": False}


@router.post("/samples")
async def submit(request: Request, platform: Platform, category: Category,
                 participant: UUID, clip: UUID, consent: Literal["v1"]):
    if request.headers.get("content-type", "").split(";")[0] != "audio/wav":
        raise HTTPException(415, "Expected audio/wav")
    size = request.headers.get("content-length")
    if size and (not size.isdecimal() or len(size) > 10 or int(size) > MAX_BODY):
        raise HTTPException(413, "Recording too large")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BODY:
            raise HTTPException(413, "Recording too large")
        data.extend(chunk)
    return await run_in_threadpool(store, data, platform, category, participant, clip)


class ZipSink:
    """Unseekable ZIP output so the archive never occupies the server disk."""
    def __init__(self):
        self.buffer = bytearray()

    def write(self, data):
        self.buffer.extend(data)
        return len(data)

    def flush(self):
        pass

    def drain(self):
        data = bytes(self.buffer)
        self.buffer.clear()
        return data


def archive(files):
    sink = ZipSink()
    with zipfile.ZipFile(sink, "w", allowZip64=True) as out:
        for path in files:
            out.write(path, path.relative_to(ROOT).as_posix())
            yield sink.drain()
    yield sink.drain()


@router.get("/download")
def download(authorization: str = Header(default="")):
    secret = os.getenv("DATASET_DOWNLOAD_TOKEN", "")
    if len(secret) < 32 or not secrets.compare_digest(
            authorization.encode(), ("Bearer " + secret).encode()):
        raise HTTPException(401, "Dataset access denied")
    with locked():
        used, files = inventory()
    return StreamingResponse(archive(files), media_type="application/zip", headers={
        "Content-Disposition": 'attachment; filename="CoughScan-dataset.zip"',
        "Cache-Control": "no-store", "X-Dataset-Bytes": str(used),
        "X-Dataset-Clips": str(len(files) // 2)})
