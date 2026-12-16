// Runs the tracker and enhancer off the main thread.
importScripts('vision.js');
const { RotationTracker, Enhancer } = self.Vision;
const tracker = new RotationTracker();
const enhancer = new Enhancer();

self.onmessage = e => {
  const m = e.data;
  if (m.type !== 'frame') return;
  const t0 = performance.now();
  const frame = { data: new Uint8ClampedArray(m.buf), width: m.w, height: m.h };
  if (m.unlock) tracker.reset();
  if (m.lock) tracker.lock(frame); else tracker.update(frame);
  const s = m.settings;
  Object.assign(enhancer, { denoise: s.denoise, wb: s.wb, contrast: s.contrast, sharpen: s.sharpen });
  let out;
  if (s.enhance) out = new Uint8ClampedArray(enhancer.apply(frame, tracker.motion));
  else { enhancer.reset(); out = frame.data; }
  self.postMessage({
    type: 'result', buf: out.buffer, w: m.w, h: m.h,
    angle: tracker.angle, locked: tracker.locked, status: tracker.status,
    flow: tracker.flowInliers, motion: tracker.motion, key: tracker.keyInliers, ms: performance.now() - t0,
  }, [out.buffer]);
};
