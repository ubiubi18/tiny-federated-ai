"""Lossless integer messages for the 65×16 and 17×10 weight matrices in train.py."""
from bisect import bisect_right
from hashlib import sha256
from struct import pack
import numpy as np


def nearest(x, d):
    """Signed nearest integer, ties away from zero. Works on arrays too."""
    return (x + d // 2 - ((x < 0) & (d % 2 == 0))) // d


def log256(n):
    """Integer log2 estimate in 1/256 bits, used only to choose coding widths."""
    k = n.bit_length() - 1
    v, cost = n << (31 - k), k << 8
    for bit in reversed(range(8)):
        v = v * v >> 31
        if v >= 1 << 32:
            v >>= 1
            cost += 1 << bit
    return cost


def table(width):
    # Narrow distributions for small changes, wider ones for large changes.
    a = 3 << width
    cdf = [0]
    for x in range(-127, 128):
        t = (a << 16) // (a + x * x)
        cdf.append(cdf[-1] + 1 + (t**3 >> 27))
    cdf.append(cdf[-1] + 1 + (cdf[-1] >> 14))  # Escape for outliers
    return cdf


TABLES = [table(i) for i in range(8)]
COST = [[log256(c[-1]) - log256(b - a) for a, b in zip(c, c[1:])] for c in TABLES]
QUARTER = 1 << 30


def split(x, k):
    bits = max(0, k // 2 - 3)
    high, low = divmod(x + (1 << bits) // 2, 1 << bits)
    if abs(high) > 127:
        return k - 2 * bits, 255, 24, 2 * abs(x) - (x < 0)
    return k - 2 * bits, high + 127, bits, low


def price(x, k):
    slot, symbol, bits, _ = split(x, k)
    return COST[slot][symbol] + 256 * bits


class Coder:
    """The writer narrows an interval. The reader locates the same symbol in it."""

    def __init__(self, data=None):
        self.writing = data is None
        self.lo, self.hi = 0, 1 << 32
        self.pending, self.bits = 0, []
        if not self.writing:
            self.code = int.from_bytes(data[:4].ljust(4, b'\0'), 'big')
            self.source = ((v >> i) & 1 for v in data[4:] + bytes(4) for i in reversed(range(8)))

    def emit(self, bit):
        self.bits.append(bit)
        self.bits.extend([1 - bit] * self.pending)
        self.pending = 0

    def finish(self):
        self.pending += 1
        self.emit(int(self.lo >= QUARTER))
        self.bits.extend([0] * (-len(self.bits) % 8))
        return int(''.join(map(str, self.bits)), 2).to_bytes(len(self.bits) // 8, 'big')

    def symbol(self, value, cdf):
        width, total = self.hi - self.lo, cdf[-1]
        if not self.writing:
            rank = ((self.code - self.lo + 1) * total - 1) // width
            value = bisect_right(cdf, rank) - 1
        if not 0 <= value < len(cdf) - 1:
            raise OverflowError("Symbol outside coding range")
        self.hi = self.lo + width * cdf[value + 1] // total
        self.lo += width * cdf[value] // total
        while True:
            if self.hi <= 2 * QUARTER:
                base = 0
            elif self.lo >= 2 * QUARTER:
                base = 2 * QUARTER
            elif self.lo >= QUARTER and self.hi <= 3 * QUARTER:
                base = QUARTER
            else:
                return value
            if not self.writing:
                self.code = 2 * (self.code - base) + next(self.source)
            elif base == QUARTER:
                self.pending += 1
            else:
                self.emit(int(base != 0))
            self.lo, self.hi = 2 * (self.lo - base), 2 * (self.hi - base)

    def fixed(self, x, bits):
        return self.symbol(int(x), range((1 << bits) + 1))

    def integer(self, x, k):
        slot, high, _, low = split(x, k)
        high = self.symbol(high, TABLES[slot])
        if high == 255:
            u = self.fixed(low, 24)
            return (u >> 1) ^ -(u & 1)
        bits = (k - slot) // 2
        return ((high - 127) << bits) + self.fixed(low, bits) - (1 << bits) // 2

    def block(self, values):
        k = 31  # All zero
        if self.writing and any(values):
            k = min(range(31), key=lambda s: sum(price(x, s) for x in values))
        k = self.fixed(k, 5)
        return [0] * len(values) if k == 31 else [self.integer(x, k) for x in values]

    def sparse(self, col):
        mask = sum((x != 0) << i for i, x in enumerate(col))
        if not self.fixed(bool(mask), 1):
            return [0] * 16
        if not self.fixed(mask.bit_count() <= 12, 1):
            return self.block(col)
        mask = self.fixed(mask, 16)
        values = self.block([x - (x > 0) for i, x in enumerate(col) if mask >> i & 1])
        nz = iter(x + (x >= 0) for x in values)
        return [next(nz) if mask >> i & 1 else 0 for i in range(16)]


def factors(rows, ridge, shrink=0):
    """LDLᵀ with Q14 coefficients. Use unbounded integers for the wide products."""
    lower, diag = [], []
    for i, row in enumerate((rows.T @ rows).tolist()):
        coeff = []
        for j in range(i + 1):
            other = lower[j] if j < i else coeff
            dot = sum(a * b * d for a, b, d in zip(coeff, other, diag))
            if j < i:
                coeff.append(nearest((row[j] << 14) - nearest(dot, 1 << 14), diag[j]))
            else:
                diag.append(row[i] + ridge + nearest(row[i] * shrink, 1000) - nearest(dot, 1 << 28))
        lower.append(coeff)
    return lower, diag


def lift(row, lower, inverse=False):
    # Predict from earlier residuals, which both sides know exactly.
    out = []
    for x, coeff in zip(row, lower):
        known = row if inverse else out
        p = nearest(sum(a * b for a, b in zip(coeff, known)), 1 << 14)
        out.append(x + p if inverse else x - p)
    return out


class Exchange:
    def __init__(self, parent, shared, seed):
        self.parent = parent
        x = np.array([r for r, _ in shared], dtype=np.int64)
        y = np.array([label for _, label in shared], dtype=np.int64)
        self.context = parent.astype('<i4').tobytes() + np.column_stack((x, y)).astype('<i2').tobytes() + seed

        # Estimate updates using only the 823 common examples.
        a, b = parent[:1040].reshape(16, 65), parent[1040:].reshape(10, 17)
        h = np.maximum(x @ a.T, 0)
        scores = h @ b[:, :-1].T + 32768 * b[:, -1]
        rows = np.arange(len(y))
        truth = scores[rows, y]
        scores[rows, y] = scores.min() - 1
        k = scores.argmax(1)
        gap = truth - scores[rows, k]
        g = (b[y, :-1] - b[k, :-1]) * (h > 0)
        active = gap < 1 << 28
        updates = nearest(g[active, :, None] * x[active, None, :], 512).sum(0)
        start = (np.frombuffer(seed, 'u1').astype(np.int64) - 128) * 9
        mu = nearest(a - start[:1040].reshape(a.shape) + 3 * updates, 12)
        self.cold = (x * x).sum(0) < 160
        x[:, self.cold] = mu[:, self.cold] = 0
        self.mu = mu.ravel()
        g[gap >= 1 << 29] = nearest(g[gap >= 1 << 29], 4)
        self.pixels, dx = factors(x, 256)
        self.gates, dg = factors(g, 10, 30)
        self.scales = [[log256(max(1, nearest(u * v, 1 << 26))) for v in dg] for u in dx]

    def hidden(self, coder, change):
        cols = list(zip(*(lift(row, self.pixels) for row in change.reshape(16, 65).tolist())))
        for j in range(65):
            if not self.cold[j]:
                cols[j] = lift(cols[j], self.gates)

        def width(s, offset):
            return min(30, max(0, (s + 128 + 64 * (offset - 32)) // 256))

        def cost(offset):
            return sum(price(x, width(s, offset)) for j, col in enumerate(cols) if not self.cold[j]
                       for x, s in zip(col, self.scales[j]))

        offset = coder.fixed(min(range(64), key=cost) if coder.writing else 0, 6)
        for j, col in enumerate(cols):
            if self.cold[j]:
                cols[j] = coder.sparse(col)
            else:
                values = [coder.integer(x, width(s, offset)) for x, s in zip(col, self.scales[j])]
                cols[j] = lift(values, self.gates, inverse=True)
        return [x for row in zip(*cols) for x in lift(row, self.pixels, inverse=True)]

    def transfer(self, coder, mac, weights=None):
        # The first message carries a sum. The second carries the exact rounded mean.
        reply = mac is not None
        start = self.parent if reply else 3 * self.parent
        w = start.copy()
        if reply:
            lead = mac - 3 * self.parent
            w += nearest(4 * lead, 15)
        w[:1040] += nearest(self.mu, 5) if reply else 3 * self.mu
        delta = weights - w if coder.writing else np.zeros_like(w)
        w[:1040] += self.hidden(coder, delta[:1040])

        # Class updates cancel. Only the reply needs the column sums lost to rounding.
        origin = start[1040:].reshape(10, 17)
        target = weights[1040:].reshape(10, 17) if coder.writing else origin
        drift = coder.block((target - origin).sum(0)[:16].tolist()) if reply else 0
        cols = delta[1040:].reshape(10, 17)[:9, :16].T.tolist()
        codes = iter(coder.block([x + nearest(sum(col[:i]), 10 - i)
                                  for col in cols for i, x in enumerate(col)]))
        b = w[1040:].reshape(10, 17)
        for j in range(16):
            total = 0
            for i in range(9):
                x = next(codes) - nearest(total, 10 - i)
                total += x
                b[i, j] += x
        b[9, :16] = origin[:, :16].sum(0) + drift - b[:9, :16].sum(0)

        # Bias updates are multiples of 32768 // 512. Recover the tenth by conservation.
        steps = nearest((5 if reply else 1) * (target - origin)[:9, 16], 64)
        estimate = nearest(3 * lead[1056:1209:17], 128) if reply else np.zeros(9, dtype=np.int64)
        steps = estimate + coder.block((steps - estimate).tolist())
        bias = 64 * np.r_[steps, -steps.sum()]
        b[:, 16] = origin[:, 16] + (nearest(bias, 5) if reply else bias)
        if coder.writing and not np.array_equal(weights, w):
            raise ValueError("Weight reconstruction failed")
        return w

    def frame(self, body, mac):
        context = self.context + (b'' if mac is None else mac.astype('<i4').tobytes())
        msg = pack('>HBB', len(body), 3, 60 if mac is None else 63) + body
        return msg + sha256(sha256(context).digest() + msg).digest()[:8]

    def encode(self, weights, mac=None):
        coder = Coder()
        self.transfer(coder, mac, weights)
        return self.frame(coder.finish(), mac)

    def decode(self, packet, mac=None):
        body = packet[4:-8]
        if not body or self.frame(body, mac) != packet:
            raise ValueError("Wrong message, starting model or checksum")
        return self.transfer(Coder(body), mac)
