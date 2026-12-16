# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["opencv-python>=4.8,<5", "numpy"]
# ///
"""Stream simulated endoscope frames (raw RGB 640x480) to stdout; true angles to argv[2]."""
import json, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, cv2
import test_synthetic as T
n = int(sys.argv[1]); angles_path = sys.argv[2]
tex = T.make_texture(); rng = np.random.default_rng(3); path = T.roll_path(n)
sway = np.clip(np.cumsum(rng.normal(0, 1.5, (n, 2)), axis=0), -60, 60)
centres = []
S = tex.shape[0]
for i in range(n):
    M = cv2.getRotationMatrix2D((S / 2 + sway[i][0], S / 2 + sway[i][1]), -(path[i] - path[0]), 1.0)
    M[0, 2] += T.W / 2 - S / 2; M[1, 2] += T.H / 2 - S / 2
    Mi = cv2.invertAffineTransform(M)
    q = Mi @ np.array([T.W / 2, T.H / 2, 1.0])
    centres.append([float(q[0] - S / 2), float(q[1] - S / 2)])
with open(angles_path, "w") as fh:
    json.dump({"angles": [float(a - path[0]) for a in path], "centres": centres}, fh)
out = sys.stdout.buffer
for i in range(n):
    f = T.camera_frame(tex, path[i] - path[0], *sway[i], rng)
    out.write(cv2.cvtColor(f, cv2.COLOR_BGR2RGB).tobytes())
