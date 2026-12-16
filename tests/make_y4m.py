# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["opencv-python>=4.8,<5", "numpy"]
# ///
"""Write the simulated endoscope feed as a .y4m file (Chrome's fake camera input)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, cv2
import test_synthetic as T
n, out = int(sys.argv[1]), sys.argv[2]
tex = T.make_texture(); rng = np.random.default_rng(3); path = T.roll_path(n)
sway = np.clip(np.cumsum(rng.normal(0, 1.5, (n, 2)), axis=0), -60, 60)
with open(out, "wb") as f:
    f.write(b"YUV4MPEG2 W640 H480 F15:1 Ip A1:1 C420jpeg\n")
    for i in range(n):
        fr = T.camera_frame(tex, path[i] - path[0], *sway[i], rng)
        f.write(b"FRAME\n" + cv2.cvtColor(fr, cv2.COLOR_BGR2YUV_I420).tobytes())
