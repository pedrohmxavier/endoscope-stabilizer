// Reads raw RGB 640x480 frames on stdin; truth (angles, camera centres) from argv[2].
const { RotationTracker, Enhancer, ShiftStabilizer, wrapDeg } = require('../docs/vision.js');
const fs = require('fs');
const W = 640, H = 480, FS = W * H * 3;
let truth = null;
const T = () => (truth ||= JSON.parse(fs.readFileSync(process.argv[2])));
const tr = new RotationTracker(), en = new Enhancer();
en.sharpen = 3;
const steady = [1, 2].map(m => { const s = new ShiftStabilizer(); s.mode = m; return s; });
const shifts = [[], []];
let buf = Buffer.alloc(0), i = 0; const errs = [], tTrack = [], tEnh = []; let lost = 0;
const rgba = new Uint8ClampedArray(W * H * 4);
function frame(b) {
  for (let p = 0, q = 0; p < FS; p += 3, q += 4) { rgba[q] = b[p]; rgba[q+1] = b[p+1]; rgba[q+2] = b[p+2]; rgba[q+3] = 255; }
  const f = { data: rgba, width: W, height: H };
  let t = performance.now(), est;
  if (i === 0) { tr.lock(f); est = 0; } else est = tr.update(f);
  tTrack.push(performance.now() - t);
  steady.forEach((s, k) => shifts[k].push(s.update(tr.motion, est, W, H)));
  t = performance.now(); en.apply(f, tr.motion); tEnh.push(performance.now() - t);
  if (tr.status === 'lost') lost++;
  errs.push(Math.abs(wrapDeg(est - T().angles[i])));
  i++;
}
process.stdin.on('data', d => {
  buf = Buffer.concat([buf, d]);
  while (buf.length >= FS) { frame(buf.subarray(0, FS)); buf = buf.subarray(FS); }
});
process.stdin.on('end', () => {
  const s = [...errs].sort((a, b) => a - b), q = p => s[Math.floor(p * (s.length - 1))];
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  console.log(`frames ${i}  angle error mean ${mean(errs).toFixed(2)} median ${q(.5).toFixed(2)} p95 ${q(.95).toFixed(2)} max ${s[s.length-1].toFixed(2)} deg  lost ${lost}`);
  console.log(`time per frame: tracker ${mean(tTrack.slice(1)).toFixed(1)} ms, enhancer ${mean(tEnh).toFixed(1)} ms`);
  // Shake = how far the scene point shown at the output centre jumps per frame.
  const C = T().centres;
  const jit = sh => { let a = 0; for (let k = 1; k < i; k++) {
    const dx = (C[k][0] - (sh ? sh[k].x : 0)) - (C[k-1][0] - (sh ? sh[k-1].x : 0));
    const dy = (C[k][1] - (sh ? sh[k].y : 0)) - (C[k-1][1] - (sh ? sh[k-1].y : 0));
    a += Math.hypot(dx, dy); } return a / (i - 1); };
  const j0 = jit(null), j1 = jit(shifts[0]), j2 = jit(shifts[1]);
  console.log(`shake per frame: off ${j0.toFixed(2)} px, smooth ${j1.toFixed(2)} px, hold ${j2.toFixed(2)} px`);
  const pass = q(.95) < 2 && j1 < 0.6 * j0 && j2 < 0.6 * j0;
  console.log(pass ? 'PASS' : 'FAIL'); process.exit(pass ? 0 : 1);
});
