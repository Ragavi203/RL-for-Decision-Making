"""
Backfill of the stdlib imghdr module (removed in Python 3.13).
Copied from Python 3.12.6 to satisfy TensorBoard's import.
"""

import struct

__all__ = ["what"]


def what(file, h=None):
    if h is None:
        if isinstance(file, (str, bytes)):
            f = open(file, "rb")
            h = f.read(32)
            f.close()
        else:
            loc = file.tell()
            h = file.read(32)
            file.seek(loc)
    for tf in tests:
        res = tf(h, file)
        if res:
            return res
    return None


def test_jpeg(h, f):
    if h[6:10] in (b"JFIF", b"Exif"):
        return "jpeg"
    if h[:4] == b"\xff\xd8\xff\xdb":
        return "jpeg"
    if h[:4] == b"\xff\xd8\xff\xe0":
        return "jpeg"
    if h[:4] == b"\xff\xd8\xff\xe1":
        return "jpeg"
    return None


def test_png(h, f):
    if h.startswith(b"\211PNG\r\n\032\n"):
        return "png"
    return None


def test_gif(h, f):
    if h[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    return None


def test_tiff(h, f):
    if h[:2] in (b"II", b"MM"):
        return "tiff"
    return None


def test_rgb(h, f):
    if h[:2] == b"\001\332":
        return "rgb"
    return None


def test_pbm(h, f):
    if len(h) >= 3 and \
       h[0] == ord("P") and h[1] in b"14" and h[2] in b" \t\n\r":
        return "pbm"
    return None


def test_pgm(h, f):
    if len(h) >= 3 and \
       h[0] == ord("P") and h[1] in b"25" and h[2] in b" \t\n\r":
        return "pgm"
    return None


def test_ppm(h, f):
    if len(h) >= 3 and \
       h[0] == ord("P") and h[1] in b"36" and h[2] in b" \t\n\r":
        return "ppm"
    return None


def test_rast(h, f):
    if h[:4] == b"\x59\xA6\x6A\x95":
        return "rast"
    return None


def test_xbm(h, f):
    if h[:2] == b"/*" and h[2:6] == b" XBM":
        return "xbm"
    return None


def test_bmp(h, f):
    if h[:2] == b"BM":
        return "bmp"
    return None


def test_webp(h, f):
    if h[:4] == b"RIFF" and h[8:12] == b"WEBP":
        return "webp"
    return None


def test_exr(h, f):
    if h[:4] == b"\x76\x2f\x31\x01":
        return "exr"
    return None


tests = [
    test_bmp,
    test_exr,
    test_gif,
    test_jpeg,
    test_pbm,
    test_pgm,
    test_png,
    test_ppm,
    test_rast,
    test_rgb,
    test_tiff,
    test_webp,
    test_xbm,
]
