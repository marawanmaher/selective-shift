"""Load UCI Optdigits and compare nearest-class distances on translated images."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
DIGEST = "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"
SIZES = {"tra": 1934, "cv": 946, "wdep": 943, "windep": 1797}


def read_archive(path, fetch=False):
    path = Path(path)
    if fetch and not path.exists():
        with urlopen(URL, timeout=30) as response:
            data = response.read(2_000_000)
        if sha256(data).hexdigest() != DIGEST:
            raise ValueError("unexpected UCI download")
        with path.open("xb") as output:
            output.write(data)
    data = path.read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("archive digest mismatch")
    with ZipFile(BytesIO(data)) as archive:
        panels = {}
        for name, n in SIZES.items():
            member = archive.read("optdigits-orig." + name + ".Z")
            raw = subprocess.run(["gzip", "-dc"], input=member, check=True,
                                 stdout=subprocess.PIPE).stdout
            panels[name] = parse(raw, n)
        # Independently check the pooling, order and labels against UCI's CSV.
        x, y = panels["windep"]
        check = np.loadtxt(BytesIO(archive.read("optdigits.tes")), delimiter=",", dtype=int)
        if not np.array_equal(np.column_stack([features(x, 0), y]), check):
            raise ValueError("bitmap and UCI test features disagree")
    return panels


def parse(raw, n):
    lines = raw.splitlines()
    if len(lines) != 21 + 33 * n or lines[8] != f"ntot = {n}".encode():
        raise ValueError("bad header or sample count")
    body = lines[21:]
    labels = np.array([int(v) for v in body[32::33]])
    rows = [line for i, line in enumerate(body) if i % 33 != 32]
    bits = np.frombuffer(b"".join(rows), dtype=np.uint8) - ord("0")
    if (any(len(r) != 32 for r in rows) or np.any(bits > 1)
            or np.any((labels < 0) | (labels > 9))):
        raise ValueError("invalid bitmap or label")
    return bits.reshape(n, 32, 32), labels


def features(x, dx):
    """Zero-fill horizontally on the source grid before summing 4 x 4 cells."""
    if not -32 < dx < 32:
        raise ValueError("offset out of range")
    shifted = np.zeros_like(x)
    if dx < 0:
        shifted[:, :, :dx] = x[:, :, -dx:]
    elif dx > 0:
        shifted[:, :, dx:] = x[:, :, :-dx]
    else:
        shifted = x
    return shifted.reshape(len(x), 8, 4, 8, 4).sum(axis=(2, 4)).reshape(-1, 64)


def nearest(train, labels, queries):
    """Predict and score; distances are exact integers on the 64 bounded features."""
    x = np.asarray(train, dtype=np.float64)
    q = np.asarray(queries, dtype=np.float64)
    q2 = (q * q).sum(axis=1)
    by_class = []
    for label in range(10):
        items = x[labels == label]
        d2 = q2[:, None] + (items * items).sum(axis=1) - 2 * (q @ items.T)
        by_class.append(d2.min(axis=1))
    distances = np.stack(by_class, axis=1)
    first, second = np.partition(distances, 1, axis=1)[:, :2].T
    score = np.divide(second - first, second + first,
                      out=np.zeros_like(first), where=second + first > 0)
    return distances.argmin(axis=1), score
