"""
packed.py: the blobs' places on the palette stay squeezed until they are needed.

A formed blob keeps, for every spot inside it and on its skin, a place on the palette
(formation.Blob: idx, skin).  For a large drop at print size that is up to 1 GB, and it is
needed only for a moment, when the places are turned into colours (paint.BlobPaint.prepare).
So a blob holds a `Folded` in their stead, which gives the array when asked and takes a
tenth of the room or less.

`pack` and `unpack` do what formation.py's do, to the same bytes, with less memory on the way.
They live here, and make_art.py puts them in the others' place, because kept blobs are named
after formation.py: were that file to change, every blob would have to be formed again.
"""
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np


class Folded:
    """An array of places, squeezed.  np.asarray(it), or it[...], gives the places."""

    dtype = np.dtype(np.uint32)

    def __init__(self, squeezed):
        self.squeezed = squeezed

    @property
    def shape(self):
        return tuple(self.squeezed["shape"])

    @property
    def ndim(self):
        return len(self.shape)

    def __array__(self, dtype=None, copy=None):
        a = unpack(self.squeezed)
        return a if dtype is None else a.astype(dtype, copy=False)

    def __getitem__(self, at):
        return unpack(self.squeezed)[at]


def fold(blob):
    """Squeeze a blob's places, if it keeps any (older blobs keep inks) and they aren't yet."""
    if not isinstance(blob.idx, Folded) and blob.idx.dtype == np.uint32:
        blob.idx, blob.skin = Folded(pack(blob.idx)), Folded(pack(blob.skin))
    return blob


def _eighths(n):
    return np.cumsum([0] + [len(r) for r in np.array_split(np.empty((n, 0)), 8)])


def pack(a):
    """An array of places on the palette, squeezed without loss: they change smoothly, so the
    steps between neighbours are mostly small."""
    if isinstance(a, Folded):
        return a.squeezed
    at, z = _eighths(a.shape[0]), [None] * 32

    def part(m):
        v = a[at[m]:at[m + 1]]
        for q in range(2):                           # the low half of each number, then the high half
            p = (v >> 16 if q else v & 0xFFFF).astype(np.uint16)
            p[..., 1:] -= p[..., :-1].copy()
            b = p.view(np.uint8).reshape(p.shape + (2,))
            for r in range(2):
                z[8 * (2 * q + r) + m] = zlib.compress(np.ascontiguousarray(b[..., r]), 1)

    with ThreadPoolExecutor(2) as ex:
        list(ex.map(part, range(8)))
    return dict(shape=a.shape, z=z)


def unpack(d):
    """What pack() squeezed.  An eighth of the rows at a time, so that little more memory is
    needed on the way than the array itself takes."""
    shape, z = tuple(d["shape"]), d["z"]
    out, at = np.empty(shape, np.uint32), _eighths(shape[0])

    def part(m):
        o = out[at[m]:at[m + 1]]
        for q in (1, 0):                             # the high half of each number, then the low half
            b = np.empty(o.shape + (2,), np.uint8)
            for r in range(2):
                b[..., r] = np.frombuffer(zlib.decompress(z[8 * (2 * q + r) + m]), np.uint8).reshape(o.shape)
            w = b.reshape(o.shape[:-1] + (2 * o.shape[-1],)).view(np.uint16)
            np.cumsum(w, axis=-1, dtype=np.uint16, out=w)
            if q:
                o[...] = w
                o <<= 16
            else:
                o |= w

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(part, range(8)))
    return out
