from __future__ import annotations

import io

import numpy as np
from PIL import Image, PngImagePlugin

from mineral_id.data.metadata import strip_metadata


def _jpeg(orientation: int = 1) -> bytes:
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (24, 40, 3), dtype=np.uint8))
    exif = Image.Exif()
    exif[0x010F] = "SomeCamera"  # Make
    exif[0x0112] = orientation
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif, comment=b"secret", icc_profile=b"\0" * 128)
    return buf.getvalue()


def test_jpeg_metadata_removed_pixels_kept() -> None:
    src = _jpeg()
    out = strip_metadata(src)
    a, b = Image.open(io.BytesIO(src)), Image.open(io.BytesIO(out))
    assert not b.getexif()
    assert "comment" not in b.info
    assert b.info.get("icc_profile") == b"\0" * 128  # colour profile kept
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_jpeg_rotation_baked_in() -> None:
    out = Image.open(io.BytesIO(strip_metadata(_jpeg(orientation=6))))
    assert not out.getexif()
    assert out.size == (24, 40)  # rotated 90 degrees: width and height swap


def test_png_text_chunks_removed() -> None:
    info = PngImagePlugin.PngInfo()
    info.add_text("Author", "someone")
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, "PNG", pnginfo=info)
    out = Image.open(io.BytesIO(strip_metadata(buf.getvalue())))
    assert "Author" not in out.info
    assert out.getpixel((0, 0)) == (255, 0, 0)
