"""Strip embedded metadata (EXIF, XMP, IPTC, comments) from image bytes.

JPEG and PNG are rewritten losslessly by dropping metadata segments/chunks; pixels are
untouched. Colour-relevant data is kept: JFIF (APP0), ICC profiles (APP2) and the Adobe
marker (APP14, needed to decode CMYK/YCCK) in JPEG; gAMA/cHRM/sRGB/iCCP in PNG.

A JPEG whose EXIF orientation is not "normal" is the one exception: dropping the tag would
show it rotated, so it is rotated for real and re-encoded at high quality.
"""

from __future__ import annotations

import io
import struct

from PIL import Image, ImageOps

_JPEG_KEEP_APP = {0xE0, 0xE2, 0xEE}  # APP0 JFIF, APP2 ICC, APP14 Adobe
_PNG_DROP = {b"tEXt", b"zTXt", b"iTXt", b"eXIf", b"tIME"}
_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _jpeg_orientation(data: bytes) -> int:
    try:
        return int(Image.open(io.BytesIO(data)).getexif().get(0x0112, 1))
    except Exception:
        return 1


def _strip_jpeg(data: bytes) -> bytes:
    if _jpeg_orientation(data) not in (0, 1):
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        icc = im.info.get("icc_profile")
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=95, subsampling=0, icc_profile=icc)
        data = buf.getvalue()  # re-saved without EXIF; still strip anything PIL kept
    out = bytearray(data[:2])
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            return data  # not a marker where one was expected: leave the file alone
        marker = data[i + 1]
        if marker == 0xFF:  # fill byte
            i += 1
            continue
        if marker == 0xDA:  # start of scan: the rest is entropy-coded image data
            out += data[i:]
            return bytes(out)
        if 0xD0 <= marker <= 0xD7 or marker == 0x01:  # standalone markers
            out += data[i : i + 2]
            i += 2
            continue
        (length,) = struct.unpack(">H", data[i + 2 : i + 4])
        seg = data[i : i + 2 + length]
        is_app = 0xE0 <= marker <= 0xEF
        if (is_app and marker not in _JPEG_KEEP_APP) or marker == 0xFE:  # APPn / COM
            pass
        else:
            out += seg
        i += 2 + length
    return data


def _strip_png(data: bytes) -> bytes:
    out = bytearray(_PNG_SIG)
    i = len(_PNG_SIG)
    while i + 8 <= len(data):
        (length,) = struct.unpack(">I", data[i : i + 4])
        ctype = data[i + 4 : i + 8]
        end = i + 12 + length
        if ctype not in _PNG_DROP:
            out += data[i:end]
        i = end
        if ctype == b"IEND":
            return bytes(out)
    return data


def strip_metadata(data: bytes) -> bytes:
    """Return `data` with metadata removed. Unknown formats are re-saved by Pillow."""
    if data[:2] == b"\xff\xd8":
        return _strip_jpeg(data)
    if data[:8] == _PNG_SIG:
        return _strip_png(data)
    im = Image.open(io.BytesIO(data))
    buf = io.BytesIO()
    im.save(buf, im.format or "PNG")
    return buf.getvalue()
