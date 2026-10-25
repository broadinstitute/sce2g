"""Peak-by-cell accessibility from fragments, and cell selection."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sce2g.abc import _intervals
from sce2g.abc import signal as _signal


def accessibility(fragments, peaks: pd.DataFrame, cells: Sequence[str]) -> sp.csc_matrix:
    """Binary peaks by cells matrix: 1 where a fragment of the cell overlaps the peak.

    ``fragments`` is a fragment file path or :class:`sce2g.abc.signal.Fragments`; ``peaks`` has
    ``chr``, ``start`` and ``end``.
    """
    if not isinstance(fragments, _signal.Fragments):
        fragments = _signal.Fragments.read(fragments)
    codes = pd.Index(cells).get_indexer(fragments.barcodes)[fragments.barcode_codes]
    keep = codes >= 0
    frags = pd.DataFrame(
        {"chr": fragments.chrom_codes[keep], "start": fragments.starts[keep],
         "end": fragments.ends[keep]}
    )  # fmt: skip
    peaks = pd.DataFrame(
        {"chr": pd.Index(fragments.chroms).get_indexer(peaks["chr"]),
         "start": peaks["start"].to_numpy(), "end": peaks["end"].to_numpy()}
    )  # fmt: skip
    ip, ifrag = _intervals.overlap_pairs(peaks, frags)
    cell = codes[keep][ifrag]
    out = sp.csc_matrix(
        (np.ones(len(ip)), (ip, cell)), shape=(len(peaks), len(cells)), dtype=np.float64
    )
    out.data[:] = 1.0
    return out


def select_cells(cells: Sequence[str], max_cells: int, seed: int = 123) -> list[str]:
    """All cells, or ``max_cells`` of them drawn as R's ``set.seed(seed); sample(cells, max_cells)``."""
    cells = list(cells)
    if len(cells) <= max_cells:
        return cells
    rng = RSampler(seed)
    return [cells[i] for i in rng.sample(len(cells), max_cells)]


class RSampler:
    """R's default random numbers (Mersenne-Twister, rejection sampling) for ``sample``."""

    N, M = 624, 397

    def __init__(self, seed: int):
        seed &= 0xFFFFFFFF
        for _ in range(50):
            seed = (69069 * seed + 1) & 0xFFFFFFFF
        state = []
        for _ in range(self.N + 1):
            seed = (69069 * seed + 1) & 0xFFFFFFFF
            state.append(seed)
        self.mt = state[1:]
        self.mti = self.N

    def _genrand(self) -> float:
        mt = self.mt
        if self.mti >= self.N:
            for kk in range(self.N):
                y = (mt[kk] & 0x80000000) | (mt[(kk + 1) % self.N] & 0x7FFFFFFF)
                mt[kk] = mt[(kk + self.M) % self.N] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
            self.mti = 0
        y = mt[self.mti]
        self.mti += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y * 2.3283064365386963e-10

    def unif_rand(self) -> float:
        """A uniform number in (0, 1), as R's ``unif_rand``."""
        value = self._genrand()
        if value <= 0.0:
            return 0.5 * 2.328306437080797e-10
        if 1.0 - value <= 0.0:
            return 1.0 - 0.5 * 2.328306437080797e-10
        return value

    def _rbits(self, bits: int) -> int:
        v = 0
        for _ in range(0, bits + 1, 16):
            v = 65536 * v + math.floor(self.unif_rand() * 65536)
        return v & ((1 << bits) - 1)

    def unif_index(self, n: int) -> int:
        """A uniform integer in ``[0, n)``, as R's ``R_unif_index``."""
        if n <= 0:
            return 0
        bits = math.ceil(math.log2(n))
        while True:
            v = self._rbits(bits)
            if v < n:
                return v

    def sample(self, n: int, k: int) -> list[int]:
        """``k`` of ``range(n)`` without replacement, as R's ``sample.int(n, k)`` minus one."""
        pool = list(range(n))
        out = []
        for _ in range(k):
            j = self.unif_index(n)
            out.append(pool[j])
            n -= 1
            pool[j] = pool[n]
        return out
