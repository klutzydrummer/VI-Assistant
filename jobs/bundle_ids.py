"""Home-side check of the clip ids in an omnivoice_data folder (standard library only).

WebDataset reads a tar member `name.ext` back as sample key = the text before the FIRST dot
(webdataset/tariterators.py `base_plus_ext`, regex `^((?:.*/|)[^.]+)[.]([^/]*)$`). omnivoice's
extract_audio_tokens writes each member as `{id}.npy`, so an id that contains a dot reads back
as a shorter key, several clips merge into one sample, and the label lookup raises KeyError
(omnivoice-ft-r5, ids like `le2.s178234_m`). This module repeats that rule in pure Python so the
check needs no webdataset install, and runs on the real manifests before anything is rented.
"""

import json
import os
import re
import struct
import tarfile
from pathlib import Path

# webdataset 1.0.2 tariterators.base_plus_ext
_BASE_PLUS_EXT = re.compile(r"^((?:.*/|)[^.]+)[.]([^/]*)$")
MANIFESTS = ("train", "dev", "style")
MIN_AUDIO_SECONDS = 0.1  # technical floor: below this the tokeniser has nothing to encode


def webdataset_key(member_name):
    """(key, suffix) for a tar member name, as webdataset splits it; (name, '') with no dot."""
    m = _BASE_PLUS_EXT.match(member_name)
    return (m.group(1), m.group(2)) if m else (member_name, "")


def _read_ids(path):
    return [json.loads(ln)["id"] for ln in Path(path).read_text(encoding="utf-8").splitlines()
            if ln.strip()]


def _count_lines(path):
    return sum(1 for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip())


def check_ids(folder):
    """(ok, problems, summary) for one omnivoice_data folder. `problems` are plain sentences
    naming the first offending ids and the count; `summary` is a one-line description."""
    folder = Path(folder)
    problems, ids = [], {}
    for name in MANIFESTS:
        path = folder / f"{name}_manifest.jsonl"
        if not path.is_file():
            problems.append(f"{path} is missing")
            continue
        try:
            ids[name] = _read_ids(path)
        except (ValueError, KeyError, TypeError) as e:
            problems.append(f"{path} has a row without a readable id ({e})")
    # Replay ids are made on the worker (replay-0000...), one per replay_texts.jsonl line.
    replay_texts = folder / "replay_texts.jsonl"
    if replay_texts.is_file():
        ids["replay"] = [f"replay-{i:04d}" for i in range(_count_lines(replay_texts))]
    for name, rows in ids.items():
        dotted = [i for i in rows if "." in i or webdataset_key(f"{i}.npy")[0] != i]
        if dotted:
            problems.append(
                f"{len(dotted)} of {len(rows)} {name} id(s) contain a '.', which WebDataset cuts "
                f"as the sample key (first: {', '.join(repr(i) for i in dotted[:3])}); rebuild "
                "the omnivoice_data folder with the sanitising jobs/omnivoice_data.py")
    pool = [i for name in ("train", "dev", "replay") for i in ids.get(name, [])]
    seen, dup = set(), []
    for i in pool:
        if i in seen:
            dup.append(i)
        seen.add(i)
    if dup:
        problems.append(f"{len(dup)} id(s) repeat across train/dev/replay "
                        f"(first: {', '.join(repr(i) for i in dup[:3])})")
    if "dev" in ids and "style" in ids:
        stray = [i for i in ids["style"] if i not in set(ids["dev"])]
        if stray:
            problems.append(f"{len(stray)} style id(s) are not dev ids "
                            f"(first: {', '.join(repr(i) for i in stray[:3])})")
    problems += _check_shards(folder)
    total = sum(len(v) for v in ids.values())
    return not problems, problems, f"{total} ids in {', '.join(ids) or 'no manifests'}"


def _check_shards(folder):
    """If tokenised shards are present, every tar member's webdataset key must have a label."""
    problems = []
    for lst in sorted(folder.glob("shards/*/data.lst")):
        for line in lst.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            tar_path, label_path = Path(parts[0]), Path(parts[1])
            if not (tar_path.is_file() and label_path.is_file()):
                continue
            labels = set(_read_ids(label_path))
            with tarfile.open(tar_path) as tar:
                keys = {webdataset_key(n)[0] for n in tar.getnames()}
            missing = sorted(keys - labels)
            if missing:
                problems.append(f"{tar_path.name}: {len(missing)} sample key(s) have no label "
                                f"(first: {', '.join(repr(k) for k in missing[:3])})")
    return problems


def wav_seconds(path):
    """Duration in seconds from the RIFF header alone (any PCM/float width; no audio is read).
    Raises ValueError for a file that is not a readable WAV."""
    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise ValueError("not a RIFF/WAVE file")
        rate = frame_bytes = None
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                raise ValueError("no data chunk")
            tag, size = hdr[:4], struct.unpack("<I", hdr[4:])[0]
            if tag == b"fmt ":
                fmt = f.read(size + (size & 1))
                if len(fmt) < 16:
                    raise ValueError("short fmt chunk")
                ch, rate, _, _, bits = struct.unpack("<HIIHH", fmt[2:16])
                frame_bytes = ch * ((bits + 7) // 8)
            elif tag == b"data":
                if not rate or not frame_bytes:
                    raise ValueError("data chunk before fmt chunk")
                # a streamed header may carry 0 or 0xFFFFFFFF; trust the real file size then
                left = os.fstat(f.fileno()).st_size - f.tell()
                size = left if size in (0, 0xFFFFFFFF) else min(size, left)
                return size / frame_bytes / rate
            else:
                f.seek(size + (size & 1), 1)


def check_rows(folder, min_seconds=MIN_AUDIO_SECONDS):
    """(ok, problems): train/dev manifest rows that are technically unusable: audio missing,
    unreadable, empty or shorter than `min_seconds`, or empty text. Reads only id, audio_path (or
    audio; relative to the folder) and text, never any label. Row ids are listed in full."""
    folder = Path(folder)
    problems = []
    for name in ("train", "dev"):
        path = folder / f"{name}_manifest.jsonl"
        if not path.is_file():
            continue  # check_ids already reports a missing manifest
        bad = {}
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                row = json.loads(ln)
                rid = row["id"]
            except (ValueError, KeyError, TypeError):
                continue  # check_ids reports unreadable ids
            why = []
            if not str(row.get("text") or "").strip():
                why.append("empty text")
            audio = row.get("audio_path") or row.get("audio")
            if not isinstance(audio, str) or not audio.strip():
                why.append("no audio path")
            else:
                ap = Path(audio) if os.path.isabs(audio) else folder / audio
                if not ap.is_file():
                    why.append("audio missing")
                else:
                    try:
                        sec = wav_seconds(ap)
                        if sec <= 0:
                            why.append("audio has 0 samples")
                        elif sec < min_seconds:
                            why.append(f"audio {sec:.3f}s is under {min_seconds}s")
                    except (OSError, ValueError) as e:
                        why.append(f"audio unreadable ({e})")
            if why:
                bad[rid] = "; ".join(why)
        if bad:
            problems.append(f"{len(bad)} {name} row(s) unusable: "
                            + ", ".join(f"{i} ({w})" for i, w in bad.items()))
    return not problems, problems
