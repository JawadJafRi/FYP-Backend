"""Helpers shared by the API routers: ids, streamed uploads, errors."""
import re
import secrets
import shutil
from datetime import date
from pathlib import Path

from fastapi import HTTPException, Request

from ..config import UPLOAD_TMP


def make_id(name):
    """URL-friendly id: "Islamabad F-7 north" -> "islamabad-f-7-north-3fa9c1"."""
    slug = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")[:40] or "item"
    return f"{slug}-{secrets.token_hex(3)}"


def today():
    return date.today().isoformat()


def fail(status, message, **extra):
    raise HTTPException(status_code=status, detail={"message": message, **extra} if extra else message)


def not_found(what="Item"):
    fail(404, f"{what} not found.")


def check_name(name, label="Name"):
    name = (name or "").strip()
    if not name:
        fail(422, f"{label} is required.")
    if len(name) > 60:
        fail(422, "Use 60 characters or fewer.")
    return name


def safe_filename(filename):
    name = Path(filename or "").name.strip()
    if not name:
        fail(422, "The file name is missing.")
    return name


async def save_stream(request: Request, max_bytes, suffix=""):
    """Stream the raw request body to a temporary file (no size limit in memory).

    Returns (path, size). The caller moves or deletes the file.
    """
    tmp = UPLOAD_TMP / f"{secrets.token_hex(8)}{suffix}.part"
    size = 0
    try:
        with open(tmp, "wb") as fh:
            async for chunk in request.stream():
                if not chunk:
                    continue
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(413, f"The file is larger than {max_bytes / 1e9:.0f} GB.")
                fh.write(chunk)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if size == 0:
        tmp.unlink(missing_ok=True)
        fail(422, "The uploaded file is empty.")
    return tmp, size


def move(src, dst):
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
