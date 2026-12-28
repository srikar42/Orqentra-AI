import os
import re
from contextvars import ContextVar
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

ROOT = ContextVar("root", default=None)
KINDS = {
    x: k
    for k, ext in dict(
        data="csv xlsx", documents="pdf txt", vision="jpg jpeg png", audio="mp3 wav m4a"
    ).items()
    for x in ext.split()
}


def path(name: str, kind: str) -> Path:
    root = ROOT.get() or Path(os.environ["ORQENTRA_ROOT"])
    if (
        not re.fullmatch(r"[\w][\w .()-]{0,100}\.\w+", name)
        or KINDS.get(name.split(".")[-1].lower()) != kind
    ):
        raise ValueError("Invalid filename or type")
    p = root / name
    if p.is_symlink() or p.resolve().parent != root.resolve():
        raise ValueError("Unsafe path")
    return p


def validate(name: str) -> str:
    ext = name.split(".")[-1].lower()
    kind = KINDS.get(ext, "invalid")
    p = path(name, kind)
    if not 0 < p.stat().st_size <= 10_000_000:
        raise ValueError("File size")
    with p.open("rb") as f:
        b = f.read(4096)
    if kind == "vision":
        with Image.open(p) as im:
            if im.width * im.height > 12_000_000 or im.format != (
                "PNG" if ext == "png" else "JPEG"
            ):
                raise ValueError("Image")
            im.verify()
    elif ext == "xlsx":
        with ZipFile(p) as z:
            if (
                "xl/workbook.xml" not in z.namelist()
                or sum(i.file_size for i in z.infolist()) > 25000000
            ):
                raise ValueError("Workbook")
    elif ext in ("csv", "txt"):
        if b"\0" in b:
            raise ValueError("Binary")
        p.read_text("utf-8-sig")
    elif not {
        "pdf": b.startswith(b"%PDF-"),
        "wav": b.startswith(b"RIFF") and b[8:12] == b"WAVE",
        "mp3": b.startswith(b"ID3") or (b[0] == 255 and b[1] & 224 == 224),
        "m4a": b[4:8] == b"ftyp",
    }.get(ext):
        raise ValueError("Invalid signature")
    return kind
