#!/usr/bin/env python3
"""
Does the node hear danger? Labelled sounds through its own sound chain.

Sets, splits, measures and the rule for choosing are fixed in
experiments/sounds_20261218/PROTOCOL.md: SESA (gunshot, explosion, siren, casual) and the
glass-breaking clips of ESC-50; development = SESA train + fold 1, test = the rest, once.

  --stage scores    the model's 521 marks for every window of the development clips, to
                    compare settings (SETTINGS.md beside the results tells what was tried)
  --stage dev       both versions of the node's chain on the development clips
  --stage test      the same on the test clips, once

"first": as wired until 2026-12-18 01:00, the name with the highest mark counts if it is
one of danger and reaches 0.55. "now": yamnet_classifier.DANGER, what the node does.

Usage (-I: the clips are foreign files, nothing is imported from beside them):
  python3 -I evaluation/sound_alarms.py --stage test --out experiments/sounds_20261218
"""
import argparse
import json
import site
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "edge-node")]
sys.path.append(site.getusersitepackages())
import numpy as np                                                     # noqa: E402
import yamnet_classifier as yc                                         # noqa: E402

RATE, CHUNK, PAD_S, NOISE = 16000, 1024, 1.5, 10 ** (-60 / 20)
MODEL = str(ROOT / "edge-node/models/yamnet.tflite")
KINDS = ("gunshot", "explosion", "siren", "glass", "casual")
RIGHT = {"gunshot": {"gunshot"}, "explosion": {"explosion"}, "siren": {"siren", "alarm"}, "glass": {"glass_break"}}


def clips(out, split):
    """[(path, kind)]: SESA's folder for that split (<kind>_<number>.wav), then the glass."""
    sesa = sorted((out / "sesa/SESA" / {"dev": "train", "test": "test"}[split]).glob("*.wav"))
    glass = sorted((out / "download_esc50").glob("*-39.wav"))
    return [(f, f.name.split("_")[0]) for f in sesa] + \
           [(f, "glass") for f in glass if (f.name[0] == "1") == (split == "dev")]


def played(path, seed):
    """The clip at 16 kHz between two stretches of faint noise."""
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(RATE),
                          "-f", "s16le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    n = int(PAD_S * RATE)
    x = np.concatenate([np.zeros(n, np.float32), x, np.zeros(n, np.float32)])
    return x + np.random.default_rng(seed).normal(0, NOISE, len(x)).astype(np.float32)


class Keeper(yc.YamNetClassifier):
    """The node's classifier, which also keeps the model's scores of every window."""

    def __init__(self, path):
        super().__init__(path)
        self.kept = []

    def _infer(self, waveform):
        s = super()._infer(waveform)
        self.kept.append(s)
        return s


def listen(k, x):
    """A clip through the node's classifier, as audio_monitor feeds it: the surest danger
    of both versions, {version: (name, certainty)}."""
    k.buffer.clear(), k.history.clear(), k.marks.clear(), k.kept.clear()
    first, now = (None, 0.0), (None, 0.0)
    for j in range(0, len(x) - CHUNK + 1, CHUNK):
        name, mark = k.feed_chunk(x[j:j + CHUNK])
        if name in yc.DANGER_LABELS and mark >= 0.55 and mark > first[1]:
            first = name, mark
        if k.heard[1] > now[1]:
            now = k.heard
    return {"first": first, "now": now}


def scores(out, split):
    k = Keeper(MODEL)
    names, kinds, S, n = [], [], [], []
    for i, (f, kind) in enumerate(clips(out, split)):
        listen(k, played(f, i))
        names.append(f.name), kinds.append(kind), S.append(np.array(k.kept, np.float32)), n.append(len(k.kept))
    np.savez_compressed(out / f"scores_{split}.npz", names=names, kinds=kinds, n=n, scores=np.concatenate(S))
    print(split, {q: kinds.count(q) for q in KINDS}, "windows", sum(n))


def run(out, split):
    k, rows, seconds = Keeper(MODEL), [], {}
    for i, (f, kind) in enumerate(clips(out, split)):
        x = played(f, i)
        heard = listen(k, x)
        seconds[kind] = seconds.get(kind, 0.0) + len(x) / RATE
        rows.append({"clip": f.name, "kind": kind, **{v: [h[0], round(float(h[1]), 3)] for v, h in heard.items()}})
    R = {}
    for v in ("first", "now"):
        R[v] = {}
        for kind in KINDS:
            h = [r[v][0] for r in rows if r["kind"] == kind]
            n, hit = len(h), sum(x is not None for x in h)
            R[v][kind] = {"clips": n, "danger": hit, "pct": round(100 * hit / n, 1), "ci95": wilson(hit, n)}
            if kind in RIGHT:
                R[v][kind]["right_name_pct"] = round(100 * sum(x in RIGHT[kind] for x in h) / n, 1)
        R[v]["mean_of_danger"] = round(float(np.mean([R[v][q]["pct"] for q in KINDS[:4]])), 1)
    R["seconds"] = {q: round(s) for q, s in seconds.items()}
    R["false_names_now"] = [r["now"][0] for r in rows if r["kind"] == "casual" and r["now"][0]]
    (out / f"{split}.json").write_text(json.dumps({**R, "clips": rows}, indent=1))
    for v in ("first", "now"):
        print(f"{v:6s}", "  ".join(f"{q} {R[v][q]['danger']}/{R[v][q]['clips']} = {R[v][q]['pct']} {R[v][q]['ci95']}" for q in KINDS),
              " mean of the four:", R[v]["mean_of_danger"])
    print("right name, now:", {q: R["now"][q]["right_name_pct"] for q in KINDS[:4]}, " false as:", R["false_names_now"])


def wilson(k, n, z=1.96):
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    m, h = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100 * (m - h) / d, 1), round(100 * (m + h) / d, 1)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["scores", "dev", "test"], required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out = a.out.resolve()
    if a.stage == "scores":
        scores(a.out, "dev")
    elif a.stage == "test" and (a.out / "test.json").exists():
        p.error("the test clips have been used; the result is in test.json")
    else:
        run(a.out, a.stage)


if __name__ == "__main__":
    main()
