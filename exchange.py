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


def fine_table(index):
    # Eight steps per doubling. Four Q25 squarings give the 16th power.
    base = (1024, 1117, 1218, 1328, 1448, 1579, 1722, 1878)
    a = base[index % 8] << (4 + index // 8)
    cdf = [0]
    for x in range(-127, 128):
        z = (a << 25) // (a + 1024 * x * x)
        for _ in range(4):
            z = (z * z + (1 << 24)) >> 25
        cdf.append(cdf[-1] + 1 + ((z + 8) >> 4))
    cdf.append(cdf[-1] + 1 + (cdf[-1] >> 15))
    return cdf


TABLES = [table(i) for i in range(8)] + [fine_table(i) for i in range(64)]
COST = [[log256(c[-1]) - log256(b - a) for a, b in zip(c, c[1:])] for c in TABLES]
QUARTER = 1 << 30
# One fixed V6 profile. The offer carries its tag and four settings bytes.
PROFILE = bytes.fromhex("52 54 59 82 1e")


def width(k, fine=False):
    # Return the distribution index and the number of literal low bits.
    step = 16 if fine else 2
    bits = max(0, k // step - 3)
    return (8 if fine else 0) + k - step * bits, bits


def split(x, bits):
    high, low = divmod(x + (1 << bits) // 2, 1 << bits)
    if abs(high) > 127:
        return 255, 2 * abs(x) - (x < 0)
    return high + 127, low


def price(x, spec):
    slot, bits = spec
    symbol, _ = split(x, bits)
    return COST[slot][symbol] + 256 * (24 if symbol == 255 else bits)


def best_block(values):
    return min((sum(price(x, width(k)) for x in values) + 5 * 256, k)
               for k in range(31))


def border_cost(values):
    if not any(values):
        return 0, False
    # Compare one dense block to a presence mask followed by nonzero values.
    dense, _ = best_block(values)
    sparse, _ = best_block([x - (x > 0) for x in values if x])
    counts = [1, 1]
    for x in values:
        flag = int(x == 0)
        sparse += log256(sum(counts)) - log256(counts[flag])
        counts[flag] += 1
    return min(dense, sparse), sparse < dense


class Coder:
    """The writer narrows an interval. The reader locates the same symbol in it."""

    def __init__(self, data=None):
        self.writing = data is None
        self.recent = []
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

    def integer(self, x, spec):
        slot, bits = spec
        high, low = split(x, bits)
        high = self.symbol(high, TABLES[slot])
        if high == 255:
            u = self.fixed(low, 24)
            return (u >> 1) ^ -(u & 1)
        return ((high - 127) << bits) + self.fixed(low, bits) - (1 << bits) // 2

    def block(self, values):
        k = best_block(values)[1] if self.writing and any(values) else 31
        k = self.fixed(k, 5)
        return [0] * len(values) if k == 31 else [self.integer(x, width(k)) for x in values]

    def widths(self, values, scales):
        # Only the seven-bit offset travels. Both peers know the scales.
        levels = [(s + 16) // 32 - 64 for s in scales]

        def specs(offset):
            return (width(min(240, max(0, k + offset)), True) for k in levels)

        def cost(offset):
            return sum(map(price, values, specs(offset)))

        return specs(self.fixed(min(range(128), key=cost) if self.writing else 0, 7))

    def masked(self, col):
        counts, mask = [1, 1], []
        for x in col:
            flag = self.symbol(int(x == 0), [0, counts[0], sum(counts)])
            counts[flag] += 1
            mask.append(flag == 0)
        codes = self.block([x - (x > 0) for x, keep in zip(col, mask) if keep])
        nz = iter(x + (x >= 0) for x in codes)
        return [next(nz) if keep else 0 for keep in mask]

    def border(self, col):
        if not self.fixed(any(col), 1):
            return [0] * 16
        # A rare pixel can reuse a scaled, signed copy of a recent column.
        guesses = [[0] * 16]
        for prev in self.recent:
            for n in range(1, 9):
                v = [x * n if n <= 4 else nearest(x, n - 3) for x in prev]
                guesses.extend((v, [-x for x in v]))
        bits = 6 if len(self.recent) > 1 else 4

        def residual(i):
            return [x - y for x, y in zip(col, guesses[i])]

        def cost(i):
            price, masked = border_cost(residual(i))
            return price + (256 * (bits + 1) if i else 0), i, masked

        mode, masked = 0, False
        if self.writing:
            _, mode, masked = min(map(cost, range(len(guesses))))
        if self.recent and self.fixed(mode != 0, 1):
            mode = 1 + self.fixed(mode - 1, bits)
            if mode >= len(guesses):
                raise ValueError("Invalid column reference")
        r = residual(mode)
        if mode and self.fixed(not any(r), 1):
            r = [0] * 16
        else:
            r = self.masked(r) if self.fixed(masked, 1) else self.block(r)
        col = [x + y for x, y in zip(r, guesses[mode])]
        self.recent = [col] + self.recent[:2]
        return col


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


def lift(row, lower, inverse=False, half=False):
    # Predict from earlier residuals, which both sides know exactly.
    out = []
    for x, coeff in zip(row, lower):
        known = row if inverse else out
        p = nearest(sum(a * b for a, b in zip(coeff, known)), 1 << 14)
        if half:
            p = nearest(p, 2)
        out.append(x + p if inverse else x - p)
    return out


class Exchange:
    def __init__(self, parent, shared, seed):
        self.parent = parent
        x = np.array([r for r, _ in shared], dtype=np.int64)
        y = np.array([label for _, label in shared], dtype=np.int64)
        shared_bytes = np.column_stack((x, y)).astype('<i2').tobytes()
        # The lightweight profile binds an empty predictor table into the checksum.
        self.context = parent.astype('<i4').tobytes() + shared_bytes + seed + sha256(b'').digest() + PROFILE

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
        self.cold = (x * x).sum(0) < 160
        x[:, self.cold] = 0

        # The two directions have different integer predictors. Both are derived locally.
        self.stats = []
        z = nearest(h, 512)
        output = np.zeros_like(b[:, :16])
        np.add.at(output, y[active], z[active])
        np.subtract.at(output, k[active], z[active])
        for reply in (False, True):
            mu = nearest(a - start[:1040].reshape(a.shape) + 3 * updates, 12 if reply else 16)
            mu[:, self.cold] = 0
            gates = g.copy()
            far = gap >= (1 << (29 if reply else 28))
            gates[far] = nearest(gates[far], 4)
            pixels, dx = factors(x, 256 if reply else 64)
            hidden, dg = factors(gates, 10, 30 if reply else 10)
            scales = [[log256(max(1, nearest(u * v, 1 << 26))) for v in dg] for u in dx]
            signals = np.column_stack((np.full(len(x), 64, dtype=np.int64), z))
            if reply:
                signals[gap < 1 << 29] *= 2
            activations, da = factors(signals, 256, 150)
            self.stats.append((mu.ravel(), pixels, hidden, scales, activations, da))
        self.output = output

    def hidden(self, coder, change, pixels, gates, scales):
        cols = list(zip(*(lift(row, pixels) for row in change.reshape(16, 65).tolist())))
        values, levels = [], []
        for j, col in enumerate(cols):
            if not self.cold[j]:
                cols[j] = lift(col, gates)
                values.extend(cols[j])
                levels.extend(scales[j])
        widths = coder.widths(values, levels)
        for j, col in enumerate(cols):
            if self.cold[j]:
                cols[j] = coder.border(col)
            else:
                decoded = [coder.integer(x, next(widths)) for x in col]
                cols[j] = lift(decoded, gates, inverse=True)
        return [x for row in zip(*cols) for x in lift(row, pixels, inverse=True)]

    def transfer(self, coder, mac, weights=None):
        # The first message carries a sum. The second carries the exact rounded mean.
        reply = mac is not None
        mu, pixels, gates, scales, activations, da = self.stats[reply]
        start = self.parent if reply else 3 * self.parent
        w = start.copy()
        if reply:
            lead = mac - 3 * self.parent
            shift = nearest(4 * lead, 15)
            border = np.tile(self.cold, 16)
            shift[:1040][border] = nearest(lead[:1040][border], 5)
            w += shift
        w[:1040] += nearest(mu, 5) if reply else 3 * mu
        delta = weights[:1040] - w[:1040] if coder.writing else np.zeros_like(mu)
        w[:1040] += self.hidden(coder, delta, pixels, gates, scales)

        # Bias updates are multiples of 32768 // 512. The tenth follows by conservation.
        origin = start[1040:].reshape(10, 17)
        target = weights[1040:].reshape(10, 17) if coder.writing else origin
        b = w[1040:].reshape(10, 17)
        steps = nearest((5 if reply else 1) * (target - origin)[:9, 16], 64)
        estimate = nearest(3 * lead[1056:1209:17], 128) if reply else np.zeros(9, dtype=np.int64)
        steps = estimate + coder.block((steps - estimate).tolist())
        bias = 64 * np.r_[steps, -steps.sum()]
        bias = origin[:, 16] + (nearest(bias, 5) if reply else bias)

        # Predict output changes from the bias and earlier activation residuals.
        drift = coder.block((target - origin).sum(0)[:16].tolist()) if reply else 0
        b[:, :16] += nearest(self.output, 20 if reply else 2)
        errors = (target - b)[:9].tolist()
        rows = [lift([int(bias[i] - b[i, 16])] + row[:16], activations, half=not reply)
                for i, row in enumerate(errors)]
        cols = list(zip(*rows))[1:]
        values = [x + nearest(sum(col[:i]), 10 - i) for col in cols for i, x in enumerate(col)]
        if reply:
            widths = coder.widths(values, [log256(d) - 18 * 256 for d in da[1:] for _ in range(9)])
            codes = iter(map(coder.integer, values, widths))
        else:
            codes = iter(coder.block(values))
        for j in range(1, 17):
            total = 0
            for i, row in enumerate(rows):
                row[j] = next(codes) - nearest(total, 10 - i)
                total += row[j]
        for i, row in enumerate(rows):
            b[i, :16] += lift(row, activations, inverse=True, half=not reply)[1:]
        b[9, :16] = origin[:, :16].sum(0) + drift - b[:9, :16].sum(0)
        b[:, 16] = bias
        if coder.writing and not np.array_equal(weights, w):
            raise ValueError("Weight reconstruction failed")
        return w

    def frame(self, body, mac):
        context = self.context + (b'' if mac is None else mac.astype('<i4').tobytes())
        header = PROFILE if mac is None else bytes([128])
        msg = pack('>HB', len(body) + len(header) - 1, 6) + header + body
        return msg + sha256(sha256(context).digest() + msg).digest()[:8]

    def encode(self, weights, mac=None):
        coder = Coder()
        self.transfer(coder, mac, weights)
        return self.frame(coder.finish(), mac)

    def decode(self, packet, mac=None):
        body = packet[8 if mac is None else 4:-8]
        if not body or self.frame(body, mac) != packet:
            raise ValueError("Wrong message, starting model or checksum")
        return self.transfer(Coder(body), mac)
