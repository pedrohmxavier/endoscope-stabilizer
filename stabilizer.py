#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["opencv-python>=4.8,<5", "numpy"]
# ///
"""
Horizon-lock stabilizer for cheap USB endoscope / borescope cameras.

Hold the camera so the picture looks level, press SPACE to lock, and the app
counter-rotates every following frame so the picture stays level, however the
dangling tip twists.

How it works
  * Every frame: track corner features from the previous frame with optical
    flow and fit a similarity transform (RANSAC). Its rotation is added to the
    running angle. This step is fast and smooth, but drifts slowly.
  * Every few frames: match ORB features against a keyframe whose angle is
    known (first the one taken at lock time). This gives an absolute angle that
    pulls the running angle back and removes drift. ORB is
    rotation-invariant, so this also recovers from fast flips that the flow
    step loses. When the scene changes too much to match, a new keyframe is
    taken from the current frame.
  * The output frame is rotated by the opposite angle about the image centre.

Run:  uv run stabilizer.py            (or ./stabilizer.py)
      uv run stabilizer.py --list     list the cameras it can open
      uv run stabilizer.py --camera 1 pick a camera
      uv run stabilizer.py --video clip.mp4   try it on a recorded file

Keys (in the video window):
  SPACE  lock / unlock the level    l  re-lock to the current view
  t      steady (shift shake): off / smooth / hold
  e      image enhancement on/off (n denoise, w white balance,
         c contrast off/low/high, k sharpen off/low/high)
  [ ]    rotate the picture 1 degree (ccw / cw), { } 5 degrees, 0 reset.
         Works before locking: rotate until level, then lock; the lock keeps it.
  v      view: circle / fill (zoomed crop) / full (black corners)
  m      show the raw picture side by side
  s      save a snapshot           r  start/stop recording
  h      hide/show the overlay     q / ESC  quit
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass

import cv2
import numpy as np


def wrap_deg(a: float) -> float:
    """Wrap an angle to (-180, 180]."""
    return (a + 180.0) % 360.0 - 180.0


def similarity_angle(M: np.ndarray) -> tuple[float, float]:
    """Rotation (deg) and scale of a 2x3 partial affine (similarity) matrix."""
    a, b = M[0, 0], M[1, 0]
    return math.degrees(math.atan2(b, a)), math.hypot(a, b)


@dataclass
class Keyframe:
    kps_xy: np.ndarray  # (N, 2) float32 keypoint positions
    des: np.ndarray     # ORB descriptors
    angle: float        # rotation of this frame relative to the locked level


class RotationTracker:
    """Estimates how far the camera has rolled since the level was locked."""

    def __init__(self, work_width: int = 320, key_interval: int = 3,
                 key_gain: float = 0.3):
        self.work_width = work_width
        self.key_interval = key_interval  # frames between keyframe checks
        self.key_gain = key_gain          # how hard a keyframe match pulls
        self.clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self.orb = cv2.ORB_create(nfeatures=1000, fastThreshold=8, edgeThreshold=15,
                                  patchSize=15)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reset()

    # ----------------------------------------------------------------- state
    def reset(self) -> None:
        self.locked = False
        self.angle = 0.0          # current roll relative to the lock (deg)
        self.prev_gray = None
        self.prev_mask = None
        self.origin: Keyframe | None = None  # keyframe taken at lock time
        self.key: Keyframe | None = None     # most recent keyframe
        self.frame_idx = 0
        self.key_fail = 0
        self.status = "unlocked"
        self.flow_inliers = 0
        self.key_inliers = 0
        self.motion = None        # last frame-to-frame similarity, full-res coords
        self.work_scale = 1.0     # full-res pixels per working pixel

    def lock(self, frame: np.ndarray) -> bool:
        """Lock the level to this frame. Returns False if it has too little detail."""
        gray, mask = self._prepare(frame)
        self.reset()
        kf = self._make_keyframe(gray, mask, 0.0)
        self.locked = True
        self.origin = self.key = kf
        self.prev_gray, self.prev_mask = gray, mask
        self.status = "locked" if kf is not None else "locked (low detail)"
        return kf is not None

    # ------------------------------------------------------------ processing
    def _prepare(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = frame.shape[:2]
        scale = self.work_width / float(w)
        self.work_scale = 1.0 / scale
        small = cv2.resize(frame, (self.work_width, max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
        raw = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        gray = self.clahe.apply(cv2.GaussianBlur(raw, (3, 3), 0))
        # LED glare and the dark rim move *with* the camera, so features on them
        # would say "no rotation". Keep them out.
        mask = ((raw > 6) & (raw < 235)).astype(np.uint8) * 255
        mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
        return gray, mask

    def _make_keyframe(self, gray, mask, angle) -> Keyframe | None:
        kps, des = self.orb.detectAndCompute(gray, mask)
        if des is None or len(kps) < 20:
            return None
        xy = np.float32([k.pt for k in kps])
        return Keyframe(xy, des, angle)

    def _track_flow(self, gray) -> float | None:
        p0 = cv2.goodFeaturesToTrack(self.prev_gray, maxCorners=300, qualityLevel=0.003,
                                     minDistance=7, mask=self.prev_mask, blockSize=5)
        if p0 is None or len(p0) < 10:
            return None
        lk = dict(winSize=(21, 21), maxLevel=4,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, p0, None, **lk)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **lk)
        fb = np.linalg.norm((pb - p0).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
        if good.sum() < 10:
            return None
        M, inl = cv2.estimateAffinePartial2D(p0[good], p1[good], method=cv2.RANSAC,
                                             ransacReprojThreshold=1.5, maxIters=1000,
                                             confidence=0.995)
        if M is None:
            return None
        n = int(inl.sum())
        d_angle, scale = similarity_angle(M)
        if n < 10 or n < 0.35 * good.sum() or not 0.8 < scale < 1.25:
            return None
        self.flow_inliers = n
        Mf = M.copy()
        Mf[:, 2] *= self.work_scale
        self.motion = Mf
        return d_angle

    def _match(self, kf: Keyframe, kps_xy, des) -> float | None:
        if kf is None or des is None or len(des) < 15:
            return None
        pairs = self.matcher.knnMatch(kf.des, des, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
        if len(good) < 15:
            return None
        src = kf.kps_xy[[m.queryIdx for m in good]]
        dst = kps_xy[[m.trainIdx for m in good]]
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=3.0, maxIters=2000,
                                             confidence=0.995)
        if M is None:
            return None
        n = int(inl.sum())
        rel, scale = similarity_angle(M)
        if n < 15 or n < 0.25 * len(good) or not 0.6 < scale < 1.6:
            return None
        self.key_inliers = n
        return kf.angle + rel

    def update(self, frame: np.ndarray) -> float:
        """Feed a frame; returns the current roll angle (deg) since the lock."""
        gray, mask = self._prepare(frame)
        self.motion = None
        d = self._track_flow(gray) if self.prev_gray is not None else None
        if not self.locked:
            self.prev_gray, self.prev_mask = gray, mask
            return 0.0

        self.frame_idx += 1
        flow_ok = d is not None
        if flow_ok:
            self.angle += d
        else:
            self.flow_inliers = 0

        key_ok = False
        if not flow_ok or self.frame_idx % self.key_interval == 0:
            kps, des = self.orb.detectAndCompute(gray, mask)
            xy = np.float32([k.pt for k in kps]) if kps else None
            absolute = self._match(self.key, xy, des)
            if absolute is None and self.key is not self.origin:
                absolute = self._match(self.origin, xy, des)
            if absolute is not None:
                key_ok = True
                self.key_fail = 0
                err = wrap_deg(absolute - self.angle)
                self.angle += err * (self.key_gain if flow_ok else 1.0)
            else:
                self.key_inliers = 0
                self.key_fail += 1
                # Scene moved on: take a new keyframe while flow still knows the angle.
                if flow_ok and self.key_fail >= 2 and des is not None and len(des) >= 20:
                    self.key = Keyframe(xy, des, self.angle)
                    self.key_fail = 0

        if flow_ok:
            self.status = "tracking"
        elif key_ok:
            self.status = "recovered"
        else:
            self.status = "LOST - holding angle"
        self.prev_gray, self.prev_mask = gray, mask
        return self.angle


# ---------------------------------------------------------------- enhancement
class Enhancer:
    """Clean up a cheap endoscope picture.

    denoise   average the last few frames, lined up with the motion the tracker
              measured; where the scene really changed, the new frame wins, so
              moving things don't ghost
    wb        grey-world auto white balance, smoothed over time
    contrast  CLAHE on lightness: cuts haze, brings out texture (0 off, 1, 2)
    sharpen   unsharp mask after the denoise (0 off, 1, 2)
    """

    def __init__(self):
        self.enabled = True
        self.denoise = True
        self.wb = True
        self.contrast = 1
        self.sharpen = 1
        self.acc = None          # running average, float32, camera coords
        self.gains = None        # white balance gains (B, G, R)
        self.levels = None       # smoothed black/white points for contrast
        self.clahe = {1: cv2.createCLAHE(2.0, (8, 8)), 2: cv2.createCLAHE(3.5, (8, 8))}

    def reset(self):
        self.acc = None

    def describe(self) -> str:
        if not self.enabled:
            return "enhance OFF"
        lv = ("off", "low", "high")
        return (f"denoise {'on' if self.denoise else 'off'}  wb {'on' if self.wb else 'off'}"
                f"  contrast {lv[self.contrast]}  sharpen {lv[self.sharpen]}")

    def _temporal(self, frame, motion):
        cur = frame.astype(np.float32)
        if self.acc is None or motion is None or self.acc.shape != cur.shape:
            self.acc = cur
            return frame
        h, w = frame.shape[:2]
        prev = cv2.warpAffine(self.acc, motion, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        # Per-pixel trust in the history: high where it agrees with the new frame.
        diff = cv2.GaussianBlur(np.abs(cur - prev).max(axis=2), (7, 7), 0)
        alpha = np.clip(0.2 + (diff - 6.0) / 18.0, 0.2, 1.0)[..., None]
        self.acc = prev + alpha * (cur - prev)
        return np.clip(self.acc, 0, 255).astype(np.uint8)

    def _white_balance(self, img):
        small = cv2.resize(img, (80, 60), interpolation=cv2.INTER_AREA).reshape(-1, 3)
        lum = small.mean(axis=1)
        use = small[(lum > 20) & (lum < 235)]  # ignore clipped and black pixels
        if len(use) < 50:
            return img
        means = use.mean(axis=0)
        g = np.clip(means.mean() / np.maximum(means, 1.0), 0.6, 1.6)
        self.gains = g if self.gains is None else 0.9 * self.gains + 0.1 * g
        return cv2.convertScaleAbs(img * self.gains.astype(np.float32)[None, None, :])

    def _contrast(self, img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        L = self.clahe[self.contrast].apply(lab[..., 0])
        # CLAHE lifts blacks and dims whites; stretch back to full range
        # (black/white points smoothed over time so the picture doesn't pump).
        lo, hi = np.percentile(L[::4, ::4], (1.0, 99.7))
        lv = np.array([lo, hi], np.float32)
        self.levels = lv if self.levels is None else 0.85 * self.levels + 0.15 * lv
        lo, hi = self.levels
        if hi - lo > 40:
            L = cv2.convertScaleAbs(L, alpha=255.0 / (hi - lo), beta=-lo * 255.0 / (hi - lo))
        lab[..., 0] = L
        # Same stretch would leave colours pale: give chroma a small boost.
        ab = lab[..., 1:].astype(np.int16) - 128
        lab[..., 1:] = np.clip(ab * 1.25 + 128, 0, 255).astype(np.uint8)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _sharpen(self, img):
        amount = 0.6 if self.sharpen == 1 else 1.2
        blur = cv2.GaussianBlur(img, (0, 0), 1.6)
        return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)

    def apply(self, frame, motion):
        if not self.enabled:
            self.acc = None
            return frame
        img = self._temporal(frame, motion) if self.denoise else frame
        if not self.denoise:
            self.acc = None
        if self.wb:
            img = self._white_balance(img)
        if self.contrast:
            img = self._contrast(img)
        if self.sharpen:
            img = self._sharpen(img)
        return img


# --------------------------------------------------------------------- output
class ShiftStabilizer:
    """Removes sideways/up-down shake after the roll is compensated.

    mode 1 smooth: follows deliberate moves, drops the jitter (~0.5 s lag)
    mode 2 hold:   keeps the view still, drifting back over ~7 s
    The output is zoomed by ZOOM so there is picture to shift into; the
    correction is clamped to that margin.
    """
    ZOOM = 1.25
    MODES = ("off", "smooth", "hold")

    def __init__(self):
        self.mode = 1
        self.reset()

    def reset(self):
        self.px = self.py = self.sx = self.sy = 0.0

    def update(self, motion, angle_deg, w, h):
        """motion: 2x3 frame-to-frame similarity (full res) or None.
        Returns (x, y): shift the output by this, in frame pixels."""
        if not self.mode:
            self.reset()
            return 0.0, 0.0
        if motion is not None:
            cx, cy = w / 2.0, h / 2.0
            mx = motion[0, 0] * cx + motion[0, 1] * cy + motion[0, 2] - cx
            my = motion[1, 0] * cx + motion[1, 1] * cy + motion[1, 2] - cy
            r = math.radians(angle_deg)
            co, si = math.cos(r), math.sin(r)
            self.px += co * mx + si * my      # scene motion seen in the level picture
            self.py += -si * mx + co * my
        alpha = 0.12 if self.mode == 1 else 0.008
        self.sx += alpha * (self.px - self.sx)
        self.sy += alpha * (self.py - self.sy)
        x, y = self.sx - self.px, self.sy - self.py
        lim = min(w, h) / 2.0 * (1 - 1 / self.ZOOM)
        m = math.hypot(x, y)
        if m > lim:
            x, y = x * lim / m, y * lim / m
            self.sx, self.sy = self.px + x, self.py + y
        return x, y


VIEWS = ("circle", "fill", "full")


def render(frame: np.ndarray, angle: float, view: str, shift=None) -> np.ndarray:
    """Counter-rotate `frame` by `angle` degrees about its centre."""
    h, w = frame.shape[:2]
    zoom = math.hypot(w, h) / min(w, h) if view == "fill" else 1.0
    if shift is not None:
        zoom *= ShiftStabilizer.ZOOM
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, zoom)
    if shift is not None:
        M[0, 2] += shift[0] * zoom
        M[1, 2] += shift[1] * zoom
    out = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT)
    if view == "circle":
        # The inscribed circle is always fully covered, at any angle.
        circ = np.zeros((h, w), np.uint8)
        cv2.circle(circ, (w // 2, h // 2), min(w, h) // 2, 255, -1, cv2.LINE_AA)
        out = cv2.bitwise_and(out, out, mask=circ)
    return out


def draw_hud(img, tracker: RotationTracker, offset: float, view: str, fps: float,
             recording: bool, enhance: str = "") -> None:
    h, w = img.shape[:2]
    lines = []
    if tracker.locked:
        lines.append(f"LOCKED  roll {wrap_deg(tracker.angle):+6.1f} deg"
                     + (f"  rotated {offset:+.0f}" if offset else ""))
        lines.append(f"{tracker.status}  flow {tracker.flow_inliers}  key {tracker.key_inliers}")
    else:
        lines.append("UNLOCKED - rotate with [ ] until level, then SPACE"
                     + (f"  rotated {offset:+.0f}" if offset else ""))
    lines.append(f"view {view}   {fps:4.1f} fps" + ("   REC" if recording else ""))
    if enhance:
        lines.append(enhance)
    y = 22
    for t in lines:
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        color = (0, 0, 255) if t.startswith("LOST") or "REC" in t else (0, 255, 0)
        if t.startswith("UNLOCKED"):
            color = (0, 200, 255)
        cv2.putText(img, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        y += 22
    if tracker.locked:  # small level marks at the edges
        cy = h // 2
        for x0, x1 in ((4, 24), (w - 24, w - 4)):
            cv2.line(img, (x0, cy), (x1, cy), (0, 255, 255), 2, cv2.LINE_AA)


# ------------------------------------------------------------------- capture
def open_source(args) -> cv2.VideoCapture:
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        backend = cv2.CAP_AVFOUNDATION if os.uname().sysname == "Darwin" else cv2.CAP_ANY
        cap = cv2.VideoCapture(args.camera, backend)
        if args.res:
            w, h = (int(v) for v in args.res.lower().split("x"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {'video ' + args.video if args.video else 'camera ' + str(args.camera)}."
                         " On macOS, allow camera access for your terminal in System Settings >"
                         " Privacy & Security > Camera. Try --list.")
    return cap


def list_cameras() -> None:
    backend = cv2.CAP_AVFOUNDATION if os.uname().sysname == "Darwin" else cv2.CAP_ANY
    found = False
    for i in range(6):
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            ok, f = cap.read()
            if ok:
                found = True
                print(f"camera {i}: {f.shape[1]}x{f.shape[0]}")
        cap.release()
    if not found:
        print("No camera opened. On macOS, check camera permission for your terminal.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0, help="camera index (see --list)")
    ap.add_argument("--video", help="process a video file instead of a camera")
    ap.add_argument("--res", help="ask the camera for a resolution, e.g. 1280x720")
    ap.add_argument("--list", action="store_true", help="list cameras and exit")
    ap.add_argument("--view", choices=VIEWS, default="circle")
    ap.add_argument("--no-enhance", action="store_true", help="start with enhancement off")
    ap.add_argument("--out", default="captures", help="folder for snapshots and recordings")
    args = ap.parse_args()

    if args.list:
        list_cameras()
        return

    cap = open_source(args)
    tracker = RotationTracker()
    view, offset = args.view, 0.0
    side_by_side, hud = False, True
    writer = None
    win = "Endoscope stabilizer"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    fps, t_prev = 0.0, time.perf_counter()
    delay = 1
    if args.video:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        delay = max(1, int(1000 / src_fps))

    enhancer = Enhancer()
    steady = ShiftStabilizer()
    was_locked = False
    enhancer.enabled = not args.no_enhance
    misses = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            if args.video:
                print("end of video")
                break
            # USB endoscopes drop out on a loose plug: wait and reopen, don't quit.
            misses += 1
            if misses == 1:
                print("camera stopped sending frames, waiting for it...")
            if misses % 20 == 0:
                cap.release()
                cap = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION
                                       if os.uname().sysname == "Darwin" else cv2.CAP_ANY)
            if cv2.waitKey(100) & 0xFF in (ord("q"), 27):
                print("quit (q/ESC)")
                break
            continue
        if misses:
            print("camera is back")
            misses = 0
        angle = tracker.update(frame)
        if tracker.locked != was_locked:
            steady.reset()
            was_locked = tracker.locked
        rot = (angle if tracker.locked else 0.0) + offset   # the lock keeps your rotation
        sh = steady.update(tracker.motion, rot,
                           frame.shape[1], frame.shape[0]) if steady.mode else None
        clean = enhancer.apply(frame, tracker.motion)
        if tracker.locked or sh is not None or offset:
            out = render(clean, rot, view, sh)
        else:
            out = clean.copy()

        if writer is not None:
            writer.write(out)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now

        shown = out.copy()
        if not tracker.locked:  # level guide while setting up
            gh, gw = shown.shape[:2]
            cv2.line(shown, (0, gh // 2), (gw, gh // 2), (0, 79, 255), 1, cv2.LINE_AA)
            cv2.line(shown, (gw // 2, 0), (gw // 2, gh), (0, 79, 255), 1, cv2.LINE_AA)
        if hud:
            draw_hud(shown, tracker, offset, view, fps, writer is not None,
                     f"steady {ShiftStabilizer.MODES[steady.mode]}   " + enhancer.describe())
        if side_by_side:
            shown = np.hstack([frame, shown])
        cv2.imshow(win, shown)

        key = cv2.waitKey(delay) & 0xFF
        if key in (ord("q"), 27):
            print("quit (q/ESC)")
            break
        elif key == ord(" "):  # toggle the lock
            if tracker.locked:
                tracker.reset()
            elif not tracker.lock(frame):
                print("Locked, but the picture has little detail: tracking may be weak.")
        elif key == ord("l"):  # re-lock to the current view
            tracker.lock(frame)
        elif key == ord("t"):
            steady.mode = (steady.mode + 1) % 3
        elif key == ord("u"):
            tracker.reset()
        elif key == ord("e"):
            enhancer.enabled = not enhancer.enabled
        elif key == ord("n"):
            enhancer.denoise = not enhancer.denoise
        elif key == ord("w"):
            enhancer.wb = not enhancer.wb
        elif key == ord("c"):
            enhancer.contrast = (enhancer.contrast + 1) % 3
        elif key == ord("k"):
            enhancer.sharpen = (enhancer.sharpen + 1) % 3
        elif key == ord("["):      # counter-clockwise
            offset += 1
        elif key == ord("]"):      # clockwise
            offset -= 1
        elif key == ord("{"):
            offset += 5
        elif key == ord("}"):
            offset -= 5
        elif key == ord("0"):
            offset = 0.0
        elif key == ord("v"):
            view = VIEWS[(VIEWS.index(view) + 1) % len(VIEWS)]
        elif key == ord("m"):
            side_by_side = not side_by_side
        elif key == ord("h"):
            hud = not hud
        elif key == ord("s"):
            os.makedirs(args.out, exist_ok=True)
            path = os.path.join(args.out, time.strftime("snap-%Y%m%d-%H%M%S.png"))
            cv2.imwrite(path, out)
            print("saved", path)
        elif key == ord("r"):
            if writer is None:
                os.makedirs(args.out, exist_ok=True)
                path = os.path.join(args.out, time.strftime("rec-%Y%m%d-%H%M%S.mp4"))
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"),
                                         max(fps, 10.0), (w, h))
                print("recording", path)
            else:
                writer.release()
                writer = None
                print("recording stopped")

    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
