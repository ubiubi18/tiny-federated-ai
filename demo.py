"""Run locally, export a computer's weights, or average two exchanged files."""
from hashlib import sha256, shake_256
from io import BytesIO
from pathlib import Path
from runpy import run_path
from urllib.request import urlopen
from zipfile import ZipFile
import ssl
import sys
import numpy as np

RULE = Path(__file__).with_name("train.py")
URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
ROLES = {"mac": slice(3), "pi": slice(3, 5)}
PACKETS = {
    "mac.bin": "12c25b7a0d16020e56c46ba648c872fc48ab1ad9f286b15f0a240ab7f143643b",
    "pi.bin": "da10db05bce3667ddd42dfed35045fc249cd31577ab29876e9427382a1a79fe3",
}
MERGED = "860b1f39f75ee509155003853457f9052c4461311b72dfeb504f93d93af9bd7a"


def dataset():
    cert = Path("/etc/ssl/cert.pem")
    ctx = ssl.create_default_context(cafile=str(cert) if cert.exists() else None)
    with urlopen(URL, context=ctx, timeout=30) as reply:
        with ZipFile(BytesIO(reply.read(1_000_000))) as z:
            files = [z.read("optdigits." + ext) for ext in ("tra", "tes")]
    if [sha256(f).hexdigest() for f in files] != [
        "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
        "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
    ]:
        raise ValueError("Unexpected UCI dataset")
    train, test = [np.loadtxt(BytesIO(f), delimiter=",", dtype=np.int64) for f in files]
    train = np.array(sorted(train, key=lambda row: sha256(bytes(row.tolist())).digest()))
    center = (train[:823, :64].sum(axis=0) + 411) // 823
    for rows in (train, test):
        rows[:, :64] -= center
    return train, test


def unpack(w):
    return w[:1040].reshape(16, 65), w[1040:].reshape(10, 17)


def reference(w, rows, passes):
    # Same integer update for the common starting model and the pooled baseline.
    a, b = unpack(w.copy())
    for i in range(passes):
        for x, y in (rows if i % 2 == 0 else reversed(rows)):
            h = np.r_[np.maximum(a @ x, 0), 32768]
            s = b @ h
            k = max((j for j in range(10) if j != y), key=s.__getitem__)
            if s[y] - s[k] < 2**28:
                g = (b[y, :-1] - b[k, :-1]) * (h[:-1] > 0)
                change = np.outer(g, x)
                a += (change + 256 - (change < 0)) // 512
                step = (h + 256) // 512
                b[y] += step
                b[k] -= step
    return np.r_[a.ravel(), b.ravel()]


def packet(w):
    if np.abs(w).max() >= 2**31:
        raise OverflowError("Weight does not fit in int32")
    return w.astype("<i4").tobytes()


def export(role, a, b, groups):
    # Load the rule with no groups, then train only this computer's copies.
    learn = run_path(str(RULE), init_globals=dict(A=a, B=b, D=[]))["f"]
    body = b"".join(packet(learn(group)) for group in groups[ROLES[role]])
    name = role + ".bin"
    if sha256(body).hexdigest() != PACKETS[name]:
        raise ValueError("Unexpected weights for " + role)
    with open(name, "xb") as out:
        out.write(body)
    print(name, len(body), "bytes")


def receive(first):
    blocks = []
    for name, digest in PACKETS.items():
        with open(name, "rb") as f:
            body = f.read(3 * 4840 + 1)
        if sha256(body).hexdigest() != digest:
            raise ValueError("Unexpected weights in " + name)
        blocks.extend(np.frombuffer(body, "<i4").reshape(-1, 1210))
    return np.array(blocks if first == "mac.bin" else blocks[::-1], dtype=np.int64)


def main(args):
    local = not args
    exporting = len(args) == 1 and args[0] in ROLES
    if not (local or exporting or sorted(args) == sorted(PACKETS)):
        sys.exit("Usage: python3 demo.py [mac | pi | mac.bin pi.bin | pi.bin mac.bin]")
    train, test = dataset()
    if local or exporting:
        seed = np.array(list(shake_256(b"integer-relu-v1").digest(1210)), dtype=np.int64)
        rows = [(np.r_[row[:64], 8], int(row[64])) for row in train]
        parent = reference((seed - 128) * 9, rows[:823], 3)
        a, b = unpack(parent)
        groups = [rows[823 + i::5] for i in range(5)]
        if exporting:
            return export(args[0], a, b, groups)
        env = dict(A=a, B=b, D=groups)
    else:
        # Feed the received tables to the same final line without retraining.
        env = dict(D=receive(args[0]), map=lambda learn, tables: tables)

    merged = run_path(str(RULE), init_globals=env)["M"]
    if sha256(packet(merged)).hexdigest() != MERGED:
        raise ValueError("Merged weights differ from the experiment")

    def report(name, weights):
        a, b = unpack(weights)
        x = np.column_stack((test[:, :64], np.full(len(test), 8)))
        h = np.maximum(x @ a.T, 0)
        pred = (h @ b[:, :-1].T + 32768 * b[:, -1]).argmax(axis=1)
        print(name, int((pred == test[:, 64]).sum()), "/", len(test))

    report("merged", merged)
    if local:
        report("pooled", reference(parent, rows[823:], 2))


if __name__ == "__main__":
    main(sys.argv[1:])
