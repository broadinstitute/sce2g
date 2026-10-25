"""BAM records as arrays, without one Python object per read.

BGZF blocks are inflated by libdeflate (from the ``deflate`` package) and records are decoded by
numba kernels, both on threads without the GIL. A record placed on a reference spans
``[pos, pos + max(reference length, 1))``, as htslib's ``bam_endpos``.
"""

from __future__ import annotations

import ctypes
import functools
import itertools
import mmap
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

WINDOW = 4096  # BGZF blocks inflated per round (at most 256 MiB)


class Unsupported(Exception):
    """Not BGZF-compressed BAM with an end-of-file block, or libdeflate is missing."""


def read_intervals(path: str | os.PathLike, threads: int = 8):
    """Reference names, and the reference id, start and end of every placed record.

    Raises :class:`Unsupported` for files this reader does not handle and ``ValueError`` for
    corrupt or truncated ones.
    """
    lib = _libdeflate()
    if lib is None:
        raise Unsupported("libdeflate is not available")
    with open(path, "rb") as f:
        if os.fstat(f.fileno()).st_size == 0:
            raise Unsupported(f"{path}: empty file")
        raw = np.frombuffer(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), np.uint8)
    offsets, sizes, lengths, status = _scan_blocks(raw)
    if status == 1:
        raise Unsupported(f"{path}: not BGZF-compressed")
    if status == 2:
        raise ValueError(f"{path}: truncated or corrupt BGZF block")
    if lengths[-1] != 0:
        raise Unsupported(f"{path}: no BGZF end-of-file block")
    inflated = np.concatenate([[0], np.cumsum(lengths)])
    names = None
    buf = carry = np.empty(0, np.uint8)
    pieces = []
    with ThreadPoolExecutor(threads) as pool:
        for a in range(0, len(offsets), WINDOW):
            b = min(a + WINDOW, len(offsets))
            size = len(carry) + inflated[b] - inflated[a]
            if len(buf) < size:
                buf = np.empty(size, np.uint8)
            window = buf[:size]
            window[: len(carry)] = carry
            dst = len(carry) + inflated[a : b + 1] - inflated[a]
            blocks = offsets[a:b], sizes[a:b], lengths[a:b]
            work = functools.partial(_inflate, lib, raw, *blocks, window, dst)
            if any(pool.map(work, *zip(*_split(b - a, 4 * threads), strict=True))):
                raise ValueError(f"{path}: corrupt BGZF block")
            start = 0
            if names is None:
                header = _header(window)
                if header is None:
                    carry = window.copy()
                    continue
                names, start = header
            used = _decode(pool, window, start, len(names), 4 * threads, pieces)
            if used < 0:
                raise ValueError(f"{path}: malformed BAM record")
            carry = window[used:].copy()
    if names is None:
        raise Unsupported(f"{path}: not a BAM file")
    if len(carry):
        raise ValueError(f"{path}: truncated BAM record")
    tids, starts, ends = (np.concatenate(p) for p in zip(*pieces, strict=True))
    return names, tids, starts, ends


def _decode(pool, buf, start, n_ref, parts, pieces) -> int:
    """Decode the whole records from ``start`` in byte ranges on threads; return where they end.

    Each range but the first guesses where its first record starts, and is decoded again from
    where the previous range ended when the guess is wrong.
    """
    bounds = np.linspace(start, len(buf), parts + 1).astype(np.int64)

    def run(r, at=None):
        lo, hi = bounds[r], bounds[r + 1]
        cap = (hi - lo) // 36 + 2
        out = np.empty(cap, np.int32), np.empty(cap, np.int64), np.empty(cap, np.int64)
        known = at is not None or r == 0
        return out, _records(buf, lo if at is None else at, hi, known, n_ref, *out)

    at = start
    for r, (out, (first, end, n, bad)) in enumerate(pool.map(run, range(parts))):
        if first != at:
            out, (first, end, n, bad) = run(r, at)
        if bad:
            return -1
        pieces.append([o[:n] for o in out])
        at = end
    return at


def _header(buf: np.ndarray) -> tuple[list[str], int] | None:
    """Reference names and where the records start, or None if the header is incomplete."""
    data = memoryview(buf)
    if len(data) < 12:
        return None
    if bytes(data[:4]) != b"BAM\x01":
        raise Unsupported("not a BAM file")
    (l_text,) = struct.unpack_from("<i", data, 4)
    at = 8 + l_text
    if len(data) < at + 4:
        return None
    (n_ref,) = struct.unpack_from("<i", data, at)
    at += 4
    names = []
    for _ in range(n_ref):
        if len(data) < at + 4:
            return None
        (l_name,) = struct.unpack_from("<i", data, at)
        if len(data) < at + 8 + l_name:
            return None
        names.append(bytes(data[at + 4 : at + 3 + l_name]).decode())
        at += 8 + l_name
    return names, at


def _split(n: int, parts: int) -> list[tuple[int, int]]:
    bounds = np.linspace(0, n, parts + 1).astype(np.int64)
    return [(int(a), int(b)) for a, b in itertools.pairwise(bounds) if b > a]


@functools.cache
def _libdeflate():
    """Libdeflate's decompressor functions through ctypes, or None."""
    try:
        import deflate._deflate

        lib = ctypes.CDLL(deflate._deflate.__file__)
        alloc = lib.libdeflate_alloc_decompressor
        free = lib.libdeflate_free_decompressor
        inflate = lib.libdeflate_gzip_decompress_ex
    except (ImportError, OSError, AttributeError):
        return None
    alloc.argtypes, alloc.restype = [], ctypes.c_size_t
    free.argtypes, free.restype = [ctypes.c_size_t], None
    inflate.argtypes, inflate.restype = [ctypes.c_size_t] * 7, ctypes.c_int
    return alloc, free, inflate


def _inflate(lib, raw, offsets, sizes, lengths, buf, dst, lo, hi) -> bool:
    """Inflate blocks ``lo:hi`` into ``buf``; True if one fails."""
    alloc, free, inflate = lib
    decompressor = alloc()
    if not decompressor:
        raise MemoryError("libdeflate could not allocate a decompressor")
    try:
        return _inflate_blocks(
            inflate, decompressor, raw, offsets, sizes, lengths, buf, dst, lo, hi
        )
    finally:
        free(decompressor)


@njit(cache=True, nogil=True)
def _inflate_blocks(inflate, decompressor, raw, offsets, sizes, lengths, buf, dst, lo, hi):
    """Inflate each block, which must be one gzip member with a matching CRC32 and length."""
    used = np.zeros(2, np.uint64)
    src = raw.ctypes.data
    out = buf.ctypes.data
    for i in range(lo, hi):
        status = inflate(
            decompressor,
            src + np.uint64(offsets[i]),
            np.uint64(sizes[i]),
            out + np.uint64(dst[i]),
            np.uint64(lengths[i]),
            used.ctypes.data,
            used.ctypes.data + np.uint64(8),
        )
        if status != 0 or used[0] != np.uint64(sizes[i]) or used[1] != np.uint64(lengths[i]):
            return True
    return False


@njit(inline="always")
def _u16(buf, i):
    p = np.uint64(i)
    return np.int64(buf[p]) | (np.int64(buf[p + np.uint64(1)]) << 8)


@njit(inline="always")
def _u32(buf, i):
    p = np.uint64(i)
    return (
        np.int64(buf[p])
        | (np.int64(buf[p + np.uint64(1)]) << 8)
        | (np.int64(buf[p + np.uint64(2)]) << 16)
        | (np.int64(buf[p + np.uint64(3)]) << 24)
    )


@njit(inline="always")
def _i32(buf, i):
    x = _u32(buf, i)
    return x - ((x >> 31) << 32)


@njit(cache=True, nogil=True)
def _scan_blocks(raw):
    """Offset, size and inflated size of every BGZF block.

    The status is 1 when a block header is not BGZF's and 2 when a block is truncated or
    declares an impossible size.
    """
    n = len(raw)
    cap = n // 26 + 1
    offsets = np.empty(cap, np.int64)
    sizes = np.empty(cap, np.int64)
    lengths = np.empty(cap, np.int64)
    k = 0
    at = 0
    status = 0
    while at < n:
        if at + 18 > n:
            status = 2 if raw[at] == 31 else 1
            break
        if (
            raw[at] != 31
            or raw[at + 1] != 139
            or raw[at + 2] != 8
            or raw[at + 3] != 4
            or raw[at + 10] != 6
            or raw[at + 11] != 0
            or raw[at + 12] != 66
            or raw[at + 13] != 67
            or raw[at + 14] != 2
            or raw[at + 15] != 0
        ):
            status = 1
            break
        size = _u16(raw, at + 16) + 1
        if size < 26 or at + size > n:
            status = 2
            break
        length = _u32(raw, at + size - 4)
        if length > 65536:
            status = 2
            break
        offsets[k] = at
        sizes[k] = size
        lengths[k] = length
        k += 1
        at += size
    return offsets[:k], sizes[:k], lengths[:k], status


@njit(cache=True, nogil=True)
def _plausible(buf, at, n_ref):
    """Whether up to four records chained from ``at`` have consistent fixed fields."""
    n = len(buf)
    for checked in range(4):
        if at + 36 > n:
            return checked > 0
        size = _i32(buf, at)
        if size < 33 or at + 4 + size > n:
            return checked > 0 and size >= 33
        tid = _i32(buf, at + 4)
        l_read_name = np.int64(buf[np.uint64(at + 12)])
        n_cigar = _u16(buf, at + 16)
        l_seq = _i32(buf, at + 20)
        next_tid = _i32(buf, at + 24)
        if tid < -1 or tid >= n_ref or next_tid < -1 or next_tid >= n_ref:
            return False
        if _i32(buf, at + 8) < -1 or _i32(buf, at + 28) < -1 or l_read_name < 1 or l_seq < 0:
            return False
        if 4 * n_cigar + l_read_name + (l_seq + 1) // 2 + l_seq > size - 32:
            return False
        name = at + 36
        if buf[np.uint64(name + l_read_name - 1)] != 0:
            return False
        for j in range(l_read_name - 1):
            c = buf[np.uint64(name + j)]
            if c < 33 or c > 126:
                return False
        at += 4 + size
    return True


@njit(cache=True, nogil=True)
def _records(buf, lo, hi, known, n_ref, tid_out, pos_out, end_out):
    """Decode the records starting in ``buf[lo:hi]``; placed ones go to the output arrays.

    Unless ``known``, the first record is the first offset where :func:`_plausible` holds.
    Returns where the first record starts (-1 if none), where the last one ends, the number of
    placed records and whether a record is one htslib rejects.
    """
    n = len(buf)
    at = lo
    if not known:
        while at < hi and not _plausible(buf, at, n_ref):
            at += 1
        if at >= hi:
            return -1, at, 0, False
    first = at
    k = 0
    while at < hi and at + 4 <= n:
        size = _i32(buf, at)
        if size < 32:
            return first, at, k, True
        if at + 4 + size > n:
            break
        r = at + 4
        tid = _i32(buf, r)
        pos = _i32(buf, r + 4)
        l_read_name = np.int64(buf[np.uint64(r + 8)])
        n_cigar = _u16(buf, r + 12)
        flag = _u16(buf, r + 14)
        l_seq = _i32(buf, r + 16)
        next_tid = _i32(buf, r + 20)
        if l_seq < 0 or l_read_name < 1:
            return first, at, k, True
        if 4 * n_cigar + l_read_name + (l_seq + 1) // 2 + l_seq > size - 32:
            return first, at, k, True
        if tid < -1 or tid >= n_ref or next_tid < -1 or next_tid >= n_ref:
            return first, at, k, True
        ref_len = np.int64(0)
        if (flag & 4) == 0 and n_cigar > 0:
            query_len = np.int64(0)
            cigar = r + 32 + l_read_name
            for j in range(n_cigar):
                word = _u32(buf, cigar + 4 * j)
                kind = (0x3C1A7 >> ((word & 15) << 1)) & 3
                if kind & 1:
                    query_len += word >> 4
                if kind & 2:
                    ref_len += word >> 4
            if l_seq > 0 and query_len != l_seq:
                return first, at, k, True
        if tid >= 0 and pos >= 0:
            if k == len(tid_out):
                return first, at, k, True
            tid_out[k] = tid
            pos_out[k] = pos
            end_out[k] = pos + max(ref_len, 1)
            k += 1
        at += 4 + size
    return first, at, k, False
