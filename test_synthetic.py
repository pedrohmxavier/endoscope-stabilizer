#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["opencv-python>=4.8,<5", "numpy"]
# ///
"""
Offline check of the rotation tracker on a simulated dangling endoscope.

A texture (a photo passed with --image, or a generated one) is rolled along a
jerky random path with some sway, then degraded like a cheap endoscope: vignette,
a fixed LED glare spot, blur, noise and JPEG artefacts. The tracker locks on
frame 0 and we compare its angle with the true roll, and check that render()
really puts the picture back level.

  uv run test_synthetic.py [--image photo.jpg] [--frames 900] [--save sim.mp4]
"""
import argparse
import math

import cv2
import numpy as np

from stabilizer import RotationTracker, ShiftStabilizer, render, wrap_deg

W, H = 640, 480


def make_texture(size=1400, seed=1):
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 90, np.uint8)
    for _ in range(900):  # rust spots, pits, scratches
        c = tuple(int(v) for v in rng.integers(30, 220, 3))
        p = tuple(int(v) for v in rng.integers(0, size, 2))
        if rng.random() < 0.6:
            cv2.circle(img, p, int(rng.integers(2, 25)), c, -1, cv2.LINE_AA)
        else:
            q = tuple(int(v) for v in np.array(p) + rng.integers(-80, 80, 2))
            cv2.line(img, p, q, c, int(rng.integers(1, 5)), cv2.LINE_AA)
    return cv2.GaussianBlur(img, (5, 5), 0)


def roll_path(n, seed=2):
    """Jerky roll: slow wander, sudden swings, one fast half-turn."""
    rng = np.random.default_rng(seed)
    a, v, out = 0.0, 0.0, []
    for i in range(n):
        v = 0.9 * v + rng.normal(0, 0.6)
        if rng.random() < 0.02:
            v += rng.normal(0, 8)              # the wire flicks
        if n // 2 <= i < n // 2 + 30:
            v = 6.0                            # 180 deg in one second
        a += v
        out.append(a)
    return np.array(out)


def camera_frame(tex, angle, dx, dy, rng):
    s = tex.shape[0]
    M = cv2.getRotationMatrix2D((s / 2 + dx, s / 2 + dy), -angle, 1.0)
    M[0, 2] += W / 2 - s / 2
    M[1, 2] += H / 2 - s / 2
    f = cv2.warpAffine(tex, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot(xx - W / 2, yy - H / 2) / (W / 2)
    f *= np.clip(1.15 - 0.7 * r ** 2, 0.1, 1)[..., None]          # vignette
    f += 255 * np.exp(-((xx - 420) ** 2 + (yy - 150) ** 2) / 600.0)[..., None]  # glare
    f = cv2.GaussianBlur(f, (5, 5), 1.2) + rng.normal(0, 6, f.shape)
    f = np.clip(f, 0, 255).astype(np.uint8)
    ok, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 35])
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--frames", type=int, default=900)
    ap.add_argument("--save")
    args = ap.parse_args()

    tex = make_texture()
    if args.image:
        img = cv2.imread(args.image)
        s = int(math.hypot(*img.shape[:2])) + 10
        tex = cv2.resize(img, (s, s))
    rng = np.random.default_rng(3)
    path = roll_path(args.frames)
    sway = np.cumsum(rng.normal(0, 1.5, (args.frames, 2)), axis=0)
    sway = np.clip(sway, -60, 60)

    tracker = RotationTracker()
    writer = None
    if args.save:
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, (2 * W, H))

    errs, lost, ref, level_err = [], 0, None, []
    steadies = [ShiftStabilizer(), ShiftStabilizer()]
    steadies[1].mode = 2
    shifts, centres = [[], []], []
    S = tex.shape[0]
    for i in range(args.frames):
        f = camera_frame(tex, path[i] - path[0], *sway[i], rng)
        if i == 0:
            tracker.lock(f)
            ref = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            est = 0.0
        else:
            est = tracker.update(f)
        lost += tracker.status.startswith("LOST")
        for k, st in enumerate(steadies):
            shifts[k].append(st.update(tracker.motion, est, W, H))
        M = cv2.getRotationMatrix2D((S / 2 + sway[i][0], S / 2 + sway[i][1]), -(path[i] - path[0]), 1.0)
        M[0, 2] += W / 2 - S / 2; M[1, 2] += H / 2 - S / 2
        centres.append(cv2.invertAffineTransform(M) @ np.array([W / 2, H / 2, 1.0]))
        errs.append(abs(wrap_deg(est - (path[i] - path[0]))))
        out = render(f, est, "full")
        if i % 30 == 0 and i:  # residual roll of the output vs. the reference
            orb = cv2.ORB_create(1500)
            k1, d1 = orb.detectAndCompute(ref, None)
            k2, d2 = orb.detectAndCompute(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), None)
            ms = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
            if len(ms) > 20:
                M, _ = cv2.estimateAffinePartial2D(np.float32([k1[m.queryIdx].pt for m in ms]),
                                                   np.float32([k2[m.trainIdx].pt for m in ms]))
                if M is not None:
                    level_err.append(abs(math.degrees(math.atan2(M[1, 0], M[0, 0]))))
        if writer:
            writer.write(np.hstack([f, render(f, est, "circle")]))
    if writer:
        writer.release()

    e = np.array(errs)
    print(f"frames {args.frames}, true roll range {path.min() - path[0]:+.0f}..{path.max() - path[0]:+.0f} deg")
    print(f"angle error  mean {e.mean():.2f}  median {np.median(e):.2f}  p95 {np.percentile(e, 95):.2f}"
          f"  max {e.max():.2f} deg   lost frames {lost}")
    if level_err:
        print(f"output residual roll (sampled) mean {np.mean(level_err):.2f}  max {np.max(level_err):.2f} deg")
    C = np.array(centres)
    jit = lambda sh: np.mean(np.linalg.norm(np.diff(C - np.array(sh), axis=0), axis=1))
    j0, j1, j2 = jit(np.zeros((len(C), 2))), jit(shifts[0]), jit(shifts[1])
    print(f"shake per frame: off {j0:.2f} px, smooth {j1:.2f} px, hold {j2:.2f} px")
    ok = np.percentile(e, 95) < 2.0 and j1 < 0.6 * j0 and j2 < 0.6 * j0
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
