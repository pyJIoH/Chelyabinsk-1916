"""Keep the Apple/ISO timed-text track selectable, with its enabled flag off at startup."""

from pathlib import Path
from struct import unpack


def children(f, start, end):
    offset = start
    while offset + 8 <= end:
        f.seek(offset)
        n, tag = unpack(">I4s", f.read(8))
        head = 8
        if n == 1:
            n = unpack(">Q", f.read(8))[0]
            head = 16
        if n == 0:
            n = end - offset
        if n < head or offset + n > end:
            raise ValueError("invalid " + str(tag))
        yield tag, offset + head, offset + n
        offset += n


def disable_captions(path):
    path = Path(path)
    with path.open("r+b") as f:
        _, start, end = next(
            t for t in children(f, 0, path.stat().st_size) if t[0] == b"moov"
        )
        changes = []
        for tag, a, b in children(f, start, end):
            if tag != b"trak":
                continue
            hdrs = {kind: (u, v) for kind, u, v in children(f, a, b)}
            mdia = {kind: (u, v) for kind, u, v in children(f, *hdrs[b"mdia"])}
            f.seek(mdia[b"hdlr"][0] + 8)
            kind = f.read(4)
            if kind not in (b"sbtl", b"subt"):
                continue
            flag = hdrs[b"tkhd"][0] + 3
            f.seek(flag)
            orig = f.read(1)[0]
            if orig & 1:
                changes.append((flag, orig))
        for pos, orig in changes:
            f.seek(pos)
            f.write(bytes([orig & 254]))
    return len(changes)
