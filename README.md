# Endoscope stabilizer

Software horizon lock for cheap USB endoscope/borescope cameras. Hold the tip so
the picture is level, press **SPACE**, and the picture stays level while the
dangling tip twists.

## Phone (web app)

Open the web app in Chrome on Android, plug the endoscope in (USB-C or an OTG
adapter) and tap Start. It's the same stabilizer and enhancement, rewritten in
plain JavaScript (`docs/`), running entirely on the phone. Android 14 or newer is
usually needed for the browser to see a USB camera; iPhones can't do it.

To level: twist the picture with two fingers (or ⟲ ⟳) until it looks right,
then tap Lock; the lock keeps your rotation, and it's remembered next time.

Add it to the home screen (Chrome menu > Add to Home screen) for a full-screen app.

Test the JavaScript tracker on the simulated feed:

```sh
uv run tests/dump_frames.py 900 /tmp/angles.json | node tests/test_vision.js /tmp/angles.json
```

## Run on the Mac (Python)

```sh
uv run stabilizer.py --list        # find your endoscope's camera index
uv run stabilizer.py --camera 1    # open it
```

The first run downloads OpenCV (uv handles it). On macOS, the terminal app needs
camera permission: System Settings > Privacy & Security > Camera.

| Key | Action |
| --- | --- |
| SPACE | lock / unlock the level |
| l | re-lock to the current view |
| t | steady (shift shake): off / smooth / hold |
| e | image enhancement on/off |
| n / w | denoise / white balance on/off |
| c / k | contrast / sharpen: off, low, high |
| `[` `]` / `{` `}` | rotate the picture 1° / 5° (ccw / cw); `0` resets. Works before locking: level it, then lock |
| v | view: circle / fill (zoomed crop) / full |
| m | raw picture side by side |
| s / r | snapshot / record to `captures/` |
| h | hide overlay |
| q, ESC | quit |

## How it works

1. Each frame, corners are tracked from the previous frame (Lucas-Kanade optical
   flow, forward-backward checked) and a rotation+scale+shift is fitted with
   RANSAC. Its rotation is added to the running roll angle.
2. Every 3 frames, ORB features are matched against a keyframe of known angle
   (the lock frame first) to cancel drift and recover from fast flips. When the
   view has changed too much to match, a fresh keyframe is taken.
3. The output is rotated back by the roll angle. The default circle view always
   has picture inside it, whatever the angle.

LED glare and the dark rim are masked out, since they move with the camera and
would otherwise argue for "no rotation".

## Steady (shift)

After the roll is undone, the remaining sideways and up-down shake is removed
too. The scene's motion is measured in the level picture and the output is
shifted against it: **Smooth** follows deliberate moves (about 0.5 s lag) and
drops the jitter; **Hold** keeps the view still and drifts back over about 7 s.
The view zooms in 25% to make room, so the correction is limited to 10% of
the frame height. On the simulated feed, shake goes from 2.5 px per frame to
1.2 (smooth) and 0.5 (hold).

## Image enhancement

On by default (`--no-enhance` to start without it):

- **Denoise:** recent frames are lined up using the motion the tracker
  measured and averaged. Where the scene really changed the new frame wins, so
  nothing ghosts.
- **White balance:** grey-world, ignoring clipped pixels, smoothed over time.
- **Contrast:** CLAHE on lightness, then a black/white point stretch and a small
  colour boost, so local contrast goes up without greying the blacks.
- **Sharpen:** unsharp mask, applied after denoising.

The endoscope only delivers 640x480 at about 17 fps, and clipped highlights
can't be recovered. If the picture is blown out up close, turn down the LED
(many of these cables have a dimmer wheel).

If the camera drops out (loose USB), the app waits and reconnects instead of
quitting.

## Test without the camera

```sh
uv run test_synthetic.py --save sim.mp4
```

Simulates a jerky, swaying, degraded endoscope feed and reports the angle error.

## Limits

- It needs some texture. A blank pipe wall, fog or a fully out-of-focus picture
  gives nothing to track; the angle is then held (status `LOST`).
- It measures roll relative to what it saw, not gravity, so slow drift is
  possible over long sessions in changing scenes. Re-lock with SPACE.
