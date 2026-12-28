"""Train once per group. Exchange exact sums and round only after combining."""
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
# SHA-256 from the native M1 Max and Raspberry Pi 4 run on 2026-12-28.
PACKETS = {
    "mac.sum": "fdbdbb7f96e07795ca644fd3765ecee6d7216f256846fd07023c0d62b40a9722",
    "pi.sum": "d354d2e47ec2875fba54db4b95332bcb31c90d79435c22fab9757318637b6fc6",
}
MERGED = "860b1f39f75ee509155003853457f9052c4461311b72dfeb504f93d93af9bd7a"
PREDICTIONS = "6a2964e55a4769520455d65c0480fd28aeac5459033fd655e7c62d842f04752e"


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
    train, test = [
        np.array([list(map(int, row.split(b","))) for row in f.splitlines()], dtype=np.int64)
        for f in files
    ]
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


def encode(models):
    total = np.sum(models, axis=0, dtype=np.int64)
    if total.min() < -32768 or total.max() > 32767:
        raise OverflowError("Local sum exceeds int16")
    return total.astype("<i2").tobytes()


def decode(name, body):
    if sha256(body).hexdigest() != PACKETS[name]:
        raise ValueError("Unexpected packet for " + name)
    return np.frombuffer(body, "<i2").astype(np.int64)


def merge(packets):
    # Feed the exact sums to train.py's final line. Divide by five models, once.
    parts = [decode(name, body) for name, body in packets.items()]
    env = dict(D=parts, map=lambda _, sums: sums)
    merged = run_path(str(RULE), init_globals=env)["M"]
    if sha256(merged.astype("<i4").tobytes()).hexdigest() != MERGED:
        raise ValueError("Merged weights differ")
    return merged


def report(test, packets, peers=None, pooled=None):
    merged = merge(packets)
    x = np.column_stack((test[:, :64], np.full(len(test), 8, dtype=np.int64)))
    truth = test[:, 64]

    def predict(w):
        a, b = unpack(w)
        return (np.maximum(x @ a.T, 0) @ b[:, :-1].T + 32768 * b[:, -1]).argmax(1)

    def hits(y):
        return int((y == truth).sum())

    y = predict(merged)
    if sha256(y.astype("u1").tobytes()).hexdigest() != PREDICTIONS:
        raise ValueError("Predictions differ")
    size = sum(map(len, packets.values()))
    old = 5 * merged.size * 4  # Five int32 models.
    print(f"Weight bytes  {old:,} -> {size:,}  ({100 * (old - size) // old}% fewer)")
    if peers is not None:
        if not np.array_equal(merged, (sum(peers) + 2) // 5):
            raise ValueError("Sums and five full models disagree")
        p = np.array([predict(w) for w in peers])
        vote = np.array([(p == k).sum(0) for k in range(10)]).argmax(0)
        i = 665
        print("Digit", i + 1, "| guesses", *p[:, i], "| vote", vote[i],
              "| merged", y[i], "| label", truth[i])
        print("Best solo", max(map(hits, p)), "| vote", hits(vote), "| pooled", hits(predict(pooled)))
    print("Merged", hits(y), "/", len(test), "| Mac and Pi weights and predictions match")


def main(args):
    if args not in ([], ["mac"], ["pi"], ["merge"]):
        sys.exit("Usage: python3 demo.py [mac | pi | merge]")
    if args == ["merge"]:
        packets = {}
        for name in PACKETS:
            with open(name, "rb") as f:
                packets[name] = f.read(2421)
        return report(dataset()[1], packets)

    train, test = dataset()
    seed = np.array(list(shake_256(b"integer-relu-v1").digest(1210)), dtype=np.int64)
    rows = [(np.r_[row[:64], 8], int(row[64])) for row in train]
    parent = reference((seed - 128) * 9, rows[:823], 3)
    a, b = unpack(parent)
    # An empty group keeps the unused reduction integer while loading f.
    learn = run_path(str(RULE), init_globals=dict(A=a, B=b, D=[()]))["f"]
    groups = [rows[823 + i::5] for i in range(5)]
    if args:
        role = args[0]
        name = role + ".sum"
        body = encode([learn(g) for g in groups[ROLES[role]]])
        decode(name, body)
        with open(name, "xb") as f:
            f.write(body)
        print(name, len(body), "bytes")
        return

    peers = [learn(g) for g in groups]
    packets = {role + ".sum": encode(peers[s]) for role, s in ROLES.items()}
    report(test, packets, peers, reference(parent, rows[823:], 2))


if __name__ == "__main__":
    main(sys.argv[1:])
