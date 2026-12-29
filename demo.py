"""Train five models and reproduce both messages from the Mac and Pi."""
from hashlib import sha256, shake_256
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
from runpy import run_path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile
import ssl
import sys
import numpy as np
from exchange import Exchange

RULE = Path(__file__).with_name("train.py")
UCI = "https://archive.ics.uci.edu/static/public/"
# SHA-256 from the native M1 Max and Raspberry Pi 4 exchange on 2026-12-29.
PACKETS = {
    "mac.bin": "41de91e028487ab5650c41824cf293c171cdf4adfbf1cd51695181f6810a67f1",
    "pi.bin": "ab70f75a1b4b72254c857a23bfe90b3cfedcbe83e95cfe3ee13535681ca8acd6",
}
MERGED = "860b1f39f75ee509155003853457f9052c4461311b72dfeb504f93d93af9bd7a"
PREDICTIONS = "6a2964e55a4769520455d65c0480fd28aeac5459033fd655e7c62d842f04752e"
DUTCH = "93c2f91b66b23875d365659d2abb6dc7c422c15b4cfc5e9e727a3d589353de36"


def download(path, *members):
    cert = Path("/etc/ssl/cert.pem")
    ctx = ssl.create_default_context(cafile=str(cert) if cert.exists() else None)
    print("Downloading", Path(path).stem.replace("+", " "), flush=True)
    for attempt in range(3):
        try:
            with urlopen(UCI + path, context=ctx, timeout=90) as reply:
                with ZipFile(BytesIO(reply.read(8_000_000))) as z:
                    return [z.read(name) for name in members]
        except (OSError, IncompleteRead, BadZipFile):
            if attempt == 2:
                raise
            print("UCI download interrupted. Retrying.", flush=True)


def dataset():
    files = download("80/optical+recognition+of+handwritten+digits.zip", "optdigits.tra", "optdigits.tes")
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
    return train, test, center


def unseen(center):
    # Dutch digits. Pad 15 columns to 16, pool 2×2 ink counts, keep the first of each raster.
    raw, = download("72/multiple+features.zip", "mfeat-pix")
    if sha256(raw).hexdigest() != "70a1cd033add46614464a8740ddc23c3693765985bde52ccb6b702bff23b64f1":
        raise ValueError("Unexpected Dutch digits")
    images = np.array([list(map(int, row.split())) for row in raw.splitlines()], dtype=np.int64)
    padded = np.zeros((2000, 16, 16), dtype=np.int64)
    padded[:, :, :15] = images.reshape(2000, 16, 15)
    ink = padded.reshape(2000, 8, 2, 8, 2).sum(axis=(2, 4))
    pixels = (16 * ink.reshape(2000, 64) + 12) // 24
    unique = list(dict.fromkeys(map(tuple, pixels)))
    return np.column_stack((np.array(unique) - center, np.full(len(unique), 8, dtype=np.int64)))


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


def message(codec, name, weights, mac=None, save=False):
    if weights is None:
        with open(name, "rb") as f:
            packet = f.read(16384)
    else:
        packet = codec.encode(weights, mac)
    if sha256(packet).hexdigest() != PACKETS[name]:
        raise ValueError("Unexpected message for " + name)
    decoded = codec.decode(packet, mac)
    if weights is not None and not np.array_equal(decoded, weights):
        raise ValueError("Round trip failed for " + name)
    if save:
        with open(name, "xb") as f:
            f.write(packet)
        print(name, len(packet), "bytes")
    return decoded, len(packet)


def report(test, merged, sent, reply, center, peers=None, pooled=None):
    if sha256(merged.astype("<i4").tobytes()).hexdigest() != MERGED:
        raise ValueError("Merged weights differ")
    x = np.column_stack((test[:, :64], np.full(len(test), 8, dtype=np.int64)))
    truth = test[:, 64]

    def predict(w, inputs=x):
        a, b = unpack(w)
        return (np.maximum(inputs @ a.T, 0) @ b[:, :-1].T + 32768 * b[:, -1]).argmax(1)

    def hits(y):
        return int((y == truth).sum())

    y = predict(merged)
    if sha256(y.astype("u1").tobytes()).hexdigest() != PREDICTIONS:
        raise ValueError("Predictions differ")
    size = sent + reply
    old = 5 * merged.size * 4  # Five int32 models.
    saved = (1000 * (old - size) + old // 2) // old
    print(f"Mac {sent:,} + Pi {reply:,} = {size:,} bytes  ({saved // 10}.{saved % 10}% fewer than {old:,})")
    if peers is not None:
        if not np.array_equal(merged, (sum(peers) + 2) // 5):
            raise ValueError("Messages and five full models disagree")
        p = np.array([predict(w) for w in peers])
        vote = np.array([(p == k).sum(0) for k in range(10)]).argmax(0)
        i = 665
        print("Digit", i + 1, "| guesses", *p[:, i], "| vote", vote[i],
              "| merged", y[i], "| label", truth[i])
        print("Best solo", max(map(hits, p)), "| vote", hits(vote), "| pooled", hits(predict(pooled)))
    print(f"Merged {hits(y)} / {len(test)} | All {merged.size:,} weights and {len(y):,} predictions match")
    dutch = predict(merged, unseen(center))
    if sha256(dutch.astype("u1").tobytes()).hexdigest() != DUTCH:
        raise ValueError("Unseen predictions differ")
    print(f"Unseen Dutch digits | 0 changed predictions out of {len(dutch):,}")


def main(args):
    if args not in ([], ["mac"], ["pi"], ["merge"]):
        sys.exit("Usage: python3 demo.py [mac | pi | merge]")
    role = args[0] if args else "demo"
    train, test, center = dataset()
    seed = shake_256(b"integer-relu-v1").digest(1210)
    rows = [(np.r_[row[:64], 8], int(row[64])) for row in train]
    initial = (np.frombuffer(seed, "u1").astype(np.int64) - 128) * 9
    parent = reference(initial, rows[:823], 3)
    codec = Exchange(parent, rows[:823], seed)
    a, b = unpack(parent)
    # An empty group keeps the unused reduction integer while loading f.
    learn = run_path(str(RULE), init_globals=dict(A=a, B=b, D=[()]))["f"]

    left = [learn(rows[823 + i::5]) for i in range(3)] if role in ("demo", "mac") else []
    mac, sent = message(codec, "mac.bin", sum(left) if left else None, save=role == "mac")
    if role == "mac":
        return

    mean = None
    if role in ("demo", "pi"):
        right = [learn(rows[823 + i::5]) for i in (3, 4)]
        # Use train.py's final line on two sums. Divide by five models, once.
        env = dict(D=[mac, sum(right)], map=lambda _, sums: sums)
        mean = run_path(str(RULE), init_globals=env)["M"]
    merged, reply = message(codec, "pi.bin", mean, mac, save=role == "pi")
    if role == "demo":
        report(test, merged, sent, reply, center, left + right, reference(parent, rows[823:], 2))
    else:
        report(test, merged, sent, reply, center)


if __name__ == "__main__":
    main(sys.argv[1:])
