/*
 * Endoscope stabilizer: vision core, in plain JavaScript (no dependencies).
 *
 * RotationTracker  measures how far the camera has rolled since the level was
 *                  locked: pyramidal Lucas-Kanade flow between frames, a RANSAC
 *                  similarity fit, and drift correction against a keyframe
 *                  (the keyframe is warped by the predicted motion, then the
 *                  small remaining error is measured with flow again).
 * Enhancer         motion-compensated temporal denoise, white balance, CLAHE
 *                  contrast with a black/white point stretch, sharpening.
 *
 * Frames are {data: RGBA bytes, width, height} (an ImageData works).
 * Works in the browser (window.Vision) and in Node (require).
 */
(function (root) {
  'use strict';

  const wrapDeg = a => ((((a + 180) % 360) + 360) % 360) - 180;
  const DEG = 180 / Math.PI;

  // ------------------------------------------------------------ similarity
  // q = [a -b; b a] p + t    (rotation + uniform scale + shift)
  const sim = (a, b, tx, ty) => ({ a, b, tx, ty });
  const ID = sim(1, 0, 0, 0);
  const simAngle = m => Math.atan2(m.b, m.a) * DEG;
  const simScale = m => Math.hypot(m.a, m.b);
  const compose = (m2, m1) => sim(          // m2 after m1
    m2.a * m1.a - m2.b * m1.b, m2.a * m1.b + m2.b * m1.a,
    m2.a * m1.tx - m2.b * m1.ty + m2.tx, m2.b * m1.tx + m2.a * m1.ty + m2.ty);
  const invert = m => {
    const s = m.a * m.a + m.b * m.b, a = m.a / s, b = -m.b / s;
    return sim(a, b, -(a * m.tx - b * m.ty), -(b * m.tx + a * m.ty));
  };
  const rotAbout = (deg, cx, cy) => {      // rotation by deg about (cx, cy)
    const r = deg / DEG, a = Math.cos(r), b = Math.sin(r);
    return sim(a, b, cx - (a * cx - b * cy), cy - (b * cx + a * cy));
  };

  function mulberry32(seed) {
    return function () {
      seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Least squares similarity over the pairs with sel[i] set.
  function fitSim(P, Q, n, sel) {
    let pmx = 0, pmy = 0, qmx = 0, qmy = 0, c = 0;
    for (let i = 0; i < n; i++) if (sel[i]) {
      pmx += P[2 * i]; pmy += P[2 * i + 1]; qmx += Q[2 * i]; qmy += Q[2 * i + 1]; c++;
    }
    if (c < 2) return null;
    pmx /= c; pmy /= c; qmx /= c; qmy /= c;
    let sa = 0, sb = 0, ss = 0;
    for (let i = 0; i < n; i++) if (sel[i]) {
      const px = P[2 * i] - pmx, py = P[2 * i + 1] - pmy;
      const qx = Q[2 * i] - qmx, qy = Q[2 * i + 1] - qmy;
      sa += px * qx + py * qy; sb += px * qy - py * qx; ss += px * px + py * py;
    }
    if (ss < 1e-9) return null;
    const a = sa / ss, b = sb / ss;
    return sim(a, b, qmx - (a * pmx - b * pmy), qmy - (b * pmx + a * pmy));
  }

  function countInliers(m, P, Q, n, sel, th2, out) {
    let k = 0;
    for (let i = 0; i < n; i++) {
      if (!sel[i]) { if (out) out[i] = 0; continue; }
      const px = P[2 * i], py = P[2 * i + 1];
      const dx = m.a * px - m.b * py + m.tx - Q[2 * i];
      const dy = m.b * px + m.a * py + m.ty - Q[2 * i + 1];
      const ok = dx * dx + dy * dy < th2;
      if (out) out[i] = ok ? 1 : 0;
      if (ok) k++;
    }
    return k;
  }

  // RANSAC similarity from 2-point samples. sel marks the usable pairs.
  function ransacSim(P, Q, n, sel, thresh, iters, rnd) {
    const idx = [];
    for (let i = 0; i < n; i++) if (sel[i]) idx.push(i);
    if (idx.length < 4) return null;
    const th2 = thresh * thresh;
    let best = null, bestK = -1;
    for (let it = 0; it < iters; it++) {
      const i = idx[(rnd() * idx.length) | 0], j = idx[(rnd() * idx.length) | 0];
      if (i === j) continue;
      const dpx = P[2 * j] - P[2 * i], dpy = P[2 * j + 1] - P[2 * i + 1];
      const dqx = Q[2 * j] - Q[2 * i], dqy = Q[2 * j + 1] - Q[2 * i + 1];
      const d = dpx * dpx + dpy * dpy;
      if (d < 25) continue;                       // too close to tell a rotation
      const a = (dqx * dpx + dqy * dpy) / d, b = (dqy * dpx - dqx * dpy) / d;
      const m = sim(a, b, Q[2 * i] - (a * P[2 * i] - b * P[2 * i + 1]),
        Q[2 * i + 1] - (b * P[2 * i] + a * P[2 * i + 1]));
      const k = countInliers(m, P, Q, n, sel, th2, null);
      if (k > bestK) { bestK = k; best = m; }
    }
    if (!best) return null;
    const inl = new Uint8Array(n);
    countInliers(best, P, Q, n, sel, th2, inl);
    for (let r = 0; r < 2; r++) {               // refine on the inliers
      const m = fitSim(P, Q, n, inl);
      if (!m) break;
      best = m;
      countInliers(best, P, Q, n, sel, th2, inl);
    }
    let k = 0;
    for (let i = 0; i < n; i++) k += inl[i];
    return { m: best, inl, n: k, used: idx.length };
  }

  // ------------------------------------------------------- grey images
  function Img(w, h, d) { this.w = w; this.h = h; this.d = d || new Float32Array(w * h); }

  // Area-average RGBA down by an integer factor k into grey + validity mask.
  function prepare(frame, k) {
    const W = frame.width, H = frame.height, src = frame.data;
    const w = Math.floor(W / k), h = Math.floor(H / k), n = k * k;
    const g = new Img(w, h), raw = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let s = 0;
      for (let yy = 0; yy < k; yy++) {
        let o = ((y * k + yy) * W + x * k) * 4;
        for (let xx = 0; xx < k; xx++, o += 4) s += 0.299 * src[o] + 0.587 * src[o + 1] + 0.114 * src[o + 2];
      }
      raw[y * w + x] = s / n;
    }
    // LED glare and the dark rim move *with* the camera: features there would
    // vote for "no rotation". Mark them (dilated) as unusable.
    const bad = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) bad[i] = (raw[i] <= 6 || raw[i] >= 235) ? 1 : 0;
    const badD = boxBlur(new Img(w, h, bad), 3);
    const valid = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) valid[i] = badD.d[i] > 0 ? 0 : 1;
    g.d.set(raw);
    return { gray: smooth121(g), valid };
  }

  function smooth121(img) {               // [1 2 1]/4 separable blur
    const { w, h, d } = img, t = new Float32Array(w * h), o = new Img(w, h);
    for (let y = 0; y < h; y++) {
      const r = y * w;
      for (let x = 0; x < w; x++) {
        const l = d[r + (x > 0 ? x - 1 : 0)], c = d[r + x], rr = d[r + (x < w - 1 ? x + 1 : x)];
        t[r + x] = (l + 2 * c + rr) * 0.25;
      }
    }
    for (let y = 0; y < h; y++) {
      const u = (y > 0 ? y - 1 : 0) * w, c = y * w, dn = (y < h - 1 ? y + 1 : y) * w;
      for (let x = 0; x < w; x++) o.d[c + x] = (t[u + x] + 2 * t[c + x] + t[dn + x]) * 0.25;
    }
    return o;
  }

  // Box blur (mean) of radius r, separable, clamped edges.
  function boxBlur(img, r) {
    const { w, h, d } = img, t = new Float32Array(w * h), o = new Img(w, h), n = 2 * r + 1;
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let s = 0;
      for (let x = -r; x <= r; x++) s += d[row + Math.min(w - 1, Math.max(0, x))];
      for (let x = 0; x < w; x++) {
        t[row + x] = s / n;
        s += d[row + Math.min(w - 1, x + r + 1)] - d[row + Math.max(0, x - r)];
      }
    }
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let y = -r; y <= r; y++) s += t[Math.min(h - 1, Math.max(0, y)) * w + x];
      for (let y = 0; y < h; y++) {
        o.d[y * w + x] = s / n;
        s += t[Math.min(h - 1, y + r + 1) * w + x] - t[Math.max(0, y - r) * w + x];
      }
    }
    return o;
  }

  function pyrDown(img) {
    const s = smooth121(img), w = img.w >> 1, h = img.h >> 1, o = new Img(w, h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = (2 * y) * img.w + 2 * x;
      o.d[y * w + x] = (s.d[i] + s.d[i + 1] + s.d[i + img.w] + s.d[i + img.w + 1]) * 0.25;
    }
    return o;
  }

  function pyramid(img, levels) {
    const p = [img];
    for (let i = 1; i < levels; i++) p.push(pyrDown(p[i - 1]));
    return p;
  }

  function sample(img, x, y) {           // bilinear, clamped to the image
    const w = img.w, h = img.h, d = img.d;
    if (x < 0) x = 0; else if (x > w - 1.001) x = w - 1.001;
    if (y < 0) y = 0; else if (y > h - 1.001) y = h - 1.001;
    const x0 = x | 0, y0 = y | 0, ax = x - x0, ay = y - y0, i = y0 * w + x0;
    return (d[i] * (1 - ax) + d[i + 1] * ax) * (1 - ay) + (d[i + w] * (1 - ax) + d[i + w + 1] * ax) * ay;
  }

  // Shi-Tomasi corners, best one per grid cell, strongest first.
  function corners(img, valid, maxN, cell, border) {
    const { w, h, d } = img;
    const xx = new Float32Array(w * h), yy = new Float32Array(w * h), xy = new Float32Array(w * h);
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const i = y * w + x, gx = (d[i + 1] - d[i - 1]) * 0.5, gy = (d[i + w] - d[i - w]) * 0.5;
      xx[i] = gx * gx; yy[i] = gy * gy; xy[i] = gx * gy;
    }
    const A = boxBlur(new Img(w, h, xx), 2).d, B = boxBlur(new Img(w, h, yy), 2).d,
      C = boxBlur(new Img(w, h, xy), 2).d;
    const eig = new Float32Array(w * h);
    let mx = 0;
    for (let i = 0; i < w * h; i++) {
      const a = A[i], c = B[i], b = C[i], hm = (a - c) * 0.5;
      const e = (a + c) * 0.5 - Math.sqrt(hm * hm + b * b);
      eig[i] = e;
      if (e > mx) mx = e;
    }
    const thr = Math.max(mx * 0.005, 0.02);
    const cand = [];
    for (let cy = border; cy < h - border; cy += cell) for (let cx = border; cx < w - border; cx += cell) {
      let bi = -1, bv = thr;
      for (let y = cy; y < Math.min(cy + cell, h - border); y++) for (let x = cx; x < Math.min(cx + cell, w - border); x++) {
        const i = y * w + x;
        if (eig[i] > bv && (!valid || valid[i])) { bv = eig[i]; bi = i; }
      }
      if (bi >= 0) cand.push([bv, bi % w, (bi / w) | 0]);
    }
    cand.sort((p, q) => q[0] - p[0]);
    const n = Math.min(maxN, cand.length), pts = new Float32Array(2 * n);
    for (let i = 0; i < n; i++) { pts[2 * i] = cand[i][1]; pts[2 * i + 1] = cand[i][2]; }
    return pts;
  }

  // Pyramidal Lucas-Kanade (Bouguet). pts in level-0 coords; guess (optional)
  // gives predicted positions in B. Returns positions in B and a status array.
  function lk(pyrA, pyrB, pts, guess, half, iters) {
    const n = pts.length / 2, out = new Float32Array(2 * n), ok = new Uint8Array(n);
    const L = pyrA.length, side = 2 * half + 1, m = side * side;
    const T = new Float32Array(m), GX = new Float32Array(m), GY = new Float32Array(m);
    for (let i = 0; i < n; i++) {
      const x0 = pts[2 * i], y0 = pts[2 * i + 1];
      const top = 1 / (1 << (L - 1));
      let gx = guess ? (guess[2 * i] - x0) * top : 0, gy = guess ? (guess[2 * i + 1] - y0) * top : 0;
      let good = true;
      for (let l = L - 1; l >= 0 && good; l--) {
        const A = pyrA[l], B = pyrB[l], s = 1 / (1 << l), px = x0 * s, py = y0 * s;
        let gxx = 0, gyy = 0, gxy = 0, k = 0;
        for (let dy = -half; dy <= half; dy++) for (let dx = -half; dx <= half; dx++, k++) {
          const ix = (sample(A, px + dx + 1, py + dy) - sample(A, px + dx - 1, py + dy)) * 0.5;
          const iy = (sample(A, px + dx, py + dy + 1) - sample(A, px + dx, py + dy - 1)) * 0.5;
          T[k] = sample(A, px + dx, py + dy); GX[k] = ix; GY[k] = iy;
          gxx += ix * ix; gyy += iy * iy; gxy += ix * iy;
        }
        const det = gxx * gyy - gxy * gxy;
        const minEig = ((gxx + gyy) - Math.sqrt((gxx - gyy) * (gxx - gyy) + 4 * gxy * gxy)) / (2 * m);
        if (det < 1e-9 || minEig < 1e-3) { good = false; break; }
        let vx = 0, vy = 0;
        for (let it = 0; it < iters; it++) {
          const qx = px + gx + vx, qy = py + gy + vy;
          if (qx < -half || qy < -half || qx > B.w + half || qy > B.h + half) { good = false; break; }
          let bx = 0, by = 0; k = 0;
          for (let dy = -half; dy <= half; dy++) for (let dx = -half; dx <= half; dx++, k++) {
            const e = T[k] - sample(B, qx + dx, qy + dy);
            bx += e * GX[k]; by += e * GY[k];
          }
          const ex = (gyy * bx - gxy * by) / det, ey = (gxx * by - gxy * bx) / det;
          vx += ex; vy += ey;
          if (ex * ex + ey * ey < 1e-4) break;
        }
        if (l > 0) { gx = 2 * (gx + vx); gy = 2 * (gy + vy); }
        else {
          const fx = x0 + gx + vx, fy = y0 + gy + vy;
          if (fx < 0 || fy < 0 || fx > B.w - 1 || fy > B.h - 1) good = false;
          out[2 * i] = fx; out[2 * i + 1] = fy;
        }
      }
      ok[i] = good ? 1 : 0;
    }
    return { out, ok };
  }

  // Resample grey image + mask through similarity m (src -> dst coords).
  function warpGray(img, valid, m, w, h) {
    const inv = invert(m), o = new Img(w, h), ov = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const sx = inv.a * x - inv.b * y + inv.tx, sy = inv.b * x + inv.a * y + inv.ty;
      const i = y * w + x;
      if (sx < 1 || sy < 1 || sx > img.w - 2 || sy > img.h - 2) continue;
      o.d[i] = sample(img, sx, sy);
      ov[i] = valid[Math.round(sy) * img.w + Math.round(sx)];
    }
    return { gray: o, valid: ov };
  }

  // --------------------------------------------------------------- tracker
  const LEVELS = 4, HALF = 7;

  class RotationTracker {
    constructor(opts) {
      opts = opts || {};
      this.workWidth = opts.workWidth || 320;
      this.keyInterval = opts.keyInterval || 3;
      this.keyGain = opts.keyGain != null ? opts.keyGain : 0.3;
      this.maxCorners = opts.maxCorners || 140;
      this.rnd = mulberry32(12345);
      this.reset();
    }

    reset() {
      this.locked = false;
      this.angle = 0;          // roll since the lock, degrees
      this.prev = null;        // {gray, valid, pyr}
      this.key = null;         // {gray, valid, angle, T}  T: key coords -> current
      this.origin = null;
      this.frameIdx = 0;
      this.keyFail = 0;
      this.lost = 0;
      this.status = 'unlocked';
      this.flowInliers = 0;
      this.keyInliers = 0;
      this.motion = null;      // last frame-to-frame similarity, full-res coords
    }

    _prep(frame) {
      this.k = Math.max(1, Math.round(frame.width / this.workWidth));
      const p = prepare(frame, this.k);
      p.pyr = pyramid(p.gray, LEVELS);
      return p;
    }

    _keyframe(p, angle) {
      return { gray: p.gray, valid: p.valid, angle, T: ID };
    }

    lock(frame) {
      const p = this._prep(frame);
      this.reset();
      this.locked = true;
      this.prev = p;
      this.origin = this.key = this._keyframe(p, 0);
      const n = corners(p.gray, p.valid, this.maxCorners, 12, 8).length / 2;
      this.status = n >= 20 ? 'locked' : 'locked (low detail)';
      return n >= 20;
    }

    // Frame-to-frame motion (work coords), or null.
    _flow(cur) {
      const p0 = corners(this.prev.gray, this.prev.valid, this.maxCorners, 12, 8);
      const n = p0.length / 2;
      if (n < 10) return null;
      const f = lk(this.prev.pyr, cur.pyr, p0, null, HALF, 12);
      const b = lk(cur.pyr, this.prev.pyr, f.out, p0, HALF, 12);
      const sel = new Uint8Array(n);
      let good = 0;
      for (let i = 0; i < n; i++) {
        const ex = b.out[2 * i] - p0[2 * i], ey = b.out[2 * i + 1] - p0[2 * i + 1];
        sel[i] = f.ok[i] && b.ok[i] && ex * ex + ey * ey < 1.0 ? 1 : 0;
        good += sel[i];
      }
      if (good < 10) return null;
      const r = ransacSim(p0, f.out, n, sel, 1.5, 150, this.rnd);
      if (!r) return null;
      const s = simScale(r.m);
      if (r.n < 10 || r.n < 0.35 * good || s < 0.8 || s > 1.25) return null;
      this.flowInliers = r.n;
      return r.m;
    }

    // Measure key -> current, starting from the prediction `pred`. Returns the
    // refined similarity or null.
    _matchKey(key, cur, pred) {
      const w = cur.gray.w, h = cur.gray.h;
      const wk = warpGray(key.gray, key.valid, pred, w, h);
      const pts = corners(wk.gray, wk.valid, this.maxCorners, 12, 8);
      const n = pts.length / 2;
      if (n < 15) return null;
      const f = lk(pyramid(wk.gray, LEVELS), cur.pyr, pts, null, HALF, 12);
      const r = ransacSim(pts, f.out, n, f.ok, 2.0, 150, this.rnd);
      if (!r) return null;
      const s = simScale(r.m), da = Math.abs(simAngle(r.m));
      if (r.n < 15 || r.n < 0.4 * r.used || s < 0.85 || s > 1.18 || da > 25) return null;
      this.keyInliers = r.n;
      return compose(r.m, pred);
    }

    update(frame) {
      const cur = this._prep(frame);
      this.motion = null;
      const M = this.prev ? this._flow(cur) : null;
      if (M) {
        const k = this.k;
        this.motion = sim(M.a, M.b, M.tx * k, M.ty * k);
      } else this.flowInliers = 0;
      if (!this.locked) { this.prev = cur; return 0; }

      this.frameIdx++;
      const flowOk = !!M;
      if (flowOk) {
        this.angle += simAngle(M);
        this.key.T = compose(M, this.key.T);
        if (this.origin !== this.key) this.origin.T = compose(M, this.origin.T);
        this.lost = 0;
      } else this.lost++;

      let keyOk = false;
      if (!flowOk || this.frameIdx % this.keyInterval === 0) {
        const cx = cur.gray.w / 2, cy = cur.gray.h / 2;
        let pred = this.key.T;
        if (!flowOk) {
          // Lost: the tip may have spun. Try the key at other roll angles,
          // one guess per frame: 0, +30, -30, +60, ... 180.
          const tries = [0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180];
          pred = compose(rotAbout(tries[(this.lost - 1) % tries.length], cx, cy), pred);
        }
        let key = this.key, T = this._matchKey(key, cur, pred);
        if (!T && this.origin !== this.key && this.frameIdx % 15 === 0) {
          key = this.origin; T = this._matchKey(key, cur, key.T);
        }
        if (T) {
          keyOk = true;
          this.keyFail = 0;
          this.key = key;
          key.T = T;
          const err = wrapDeg(key.angle + simAngle(T) - this.angle);
          this.angle += err * (flowOk ? this.keyGain : 1);
        } else {
          this.keyInliers = 0;
          this.keyFail++;
          // Scene moved on: take a new keyframe while flow still knows the angle.
          if (flowOk && this.keyFail >= 2) {
            this.key = this._keyframe(cur, this.angle);
            this.keyFail = 0;
          }
        }
      }
      this.status = flowOk ? 'tracking' : keyOk ? 'recovered' : 'lost';
      this.prev = cur;
      return this.angle;
    }
  }

  // ---------------------------------------------------------------- shift
  // Removes sideways/up-down shake after the roll is compensated.
  //   mode 1 "smooth": follows deliberate moves, drops the jitter (~0.5 s lag)
  //   mode 2 "hold":   keeps the view still, drifting back over ~7 s
  // The output is zoomed by ZOOM so there is picture to shift into; the
  // correction is clamped to that margin.
  class ShiftStabilizer {
    constructor() { this.mode = 0; this.reset(); }
    static get ZOOM() { return 1.25; }
    reset() { this.px = this.py = this.sx = this.sy = 0; this.x = this.y = 0; }

    // motion: frame-to-frame similarity (full-res), or null when lost.
    // angleDeg: the roll being undone in the output. Returns {x, y}: shift
    // the output by this, in frame pixels.
    update(motion, angleDeg, w, h) {
      if (!this.mode) { this.reset(); return { x: 0, y: 0 }; }
      if (motion) {
        const cx = w / 2, cy = h / 2;
        const mx = motion.a * cx - motion.b * cy + motion.tx - cx;
        const my = motion.b * cx + motion.a * cy + motion.ty - cy;
        const r = angleDeg / DEG, co = Math.cos(r), si = Math.sin(r);
        // how far the scene moved, seen in the level (output) picture
        this.px += co * mx + si * my;
        this.py += -si * mx + co * my;
      }
      const alpha = this.mode === 1 ? 0.12 : 0.008;
      this.sx += alpha * (this.px - this.sx);
      this.sy += alpha * (this.py - this.sy);
      let x = this.sx - this.px, y = this.sy - this.py;
      const lim = Math.min(w, h) / 2 * (1 - 1 / ShiftStabilizer.ZOOM), m = Math.hypot(x, y);
      if (m > lim) { x *= lim / m; y *= lim / m; this.sx = this.px + x; this.sy = this.py + y; }
      this.x = x; this.y = y;
      return { x, y };
    }
  }

  // -------------------------------------------------------------- enhancer
  class Enhancer {
    constructor() {
      this.denoise = true;
      this.wb = true;
      this.contrast = 1;   // 0 off, 1 low, 2 high
      this.sharpen = 1;    // 0 off, 1 low, 2 high, 3 focus boost
      this.acc = null; this.tmp = null; this.out = null;
      this.gains = null; this.levels = null;
    }

    reset() { this.acc = null; }

    _temporal(src, w, h, m) {
      const n = w * h;
      if (!this.acc || this.acc.length !== 3 * n) {
        this.acc = new Float32Array(3 * n); this.tmp = new Float32Array(3 * n);
        this.diff = new Float32Array(n); m = null;
      }
      const acc = this.acc, prev = this.tmp, diff = this.diff;
      if (!m) {
        for (let i = 0, j = 0; i < n; i++, j += 4) {
          acc[3 * i] = src[j]; acc[3 * i + 1] = src[j + 1]; acc[3 * i + 2] = src[j + 2];
        }
        return;
      }
      // Bring the history into the current frame's coordinates.
      const inv = invert(m);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
        let sx = inv.a * x - inv.b * y + inv.tx, sy = inv.b * x + inv.a * y + inv.ty;
        if (sx < 0) sx = 0; else if (sx > w - 1.001) sx = w - 1.001;
        if (sy < 0) sy = 0; else if (sy > h - 1.001) sy = h - 1.001;
        const x0 = sx | 0, y0 = sy | 0, ax = sx - x0, ay = sy - y0;
        const i00 = 3 * (y0 * w + x0), i01 = i00 + 3, i10 = i00 + 3 * w, i11 = i10 + 3;
        const w00 = (1 - ax) * (1 - ay), w01 = ax * (1 - ay), w10 = (1 - ax) * ay, w11 = ax * ay;
        const o = 3 * (y * w + x), s = 4 * (y * w + x);
        let dmax = 0;
        for (let c = 0; c < 3; c++) {
          const v = acc[i00 + c] * w00 + acc[i01 + c] * w01 + acc[i10 + c] * w10 + acc[i11 + c] * w11;
          prev[o + c] = v;
          const dd = Math.abs(src[s + c] - v);
          if (dd > dmax) dmax = dd;
        }
        diff[y * w + x] = dmax;
      }
      // Trust the history only where it agrees with the new frame.
      const db = boxBlur(new Img(w, h, diff), 3).d;
      for (let i = 0; i < n; i++) {
        let al = 0.2 + (db[i] - 6) / 18;
        al = al < 0.2 ? 0.2 : al > 1 ? 1 : al;
        const o = 3 * i, s = 4 * i;
        for (let c = 0; c < 3; c++) acc[o + c] = prev[o + c] + al * (src[s + c] - prev[o + c]);
      }
    }

    // CLAHE on an 8-bit plane (8x8 tiles), returns a new Uint8Array.
    static clahe(Y, w, h, clip) {
      const tx = 8, ty = 8, tw = Math.ceil(w / tx), th = Math.ceil(h / ty);
      const luts = new Uint8Array(tx * ty * 256), hist = new Float32Array(256);
      for (let j = 0; j < ty; j++) for (let i = 0; i < tx; i++) {
        hist.fill(0);
        const x0 = i * tw, y0 = j * th, x1 = Math.min(w, x0 + tw), y1 = Math.min(h, y0 + th);
        const area = Math.max(1, (x1 - x0) * (y1 - y0));
        for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) hist[Y[y * w + x]]++;
        const lim = Math.max(1, clip * area / 256);
        let excess = 0;
        for (let v = 0; v < 256; v++) if (hist[v] > lim) { excess += hist[v] - lim; hist[v] = lim; }
        const add = excess / 256;
        let cdf = 0;
        const base = (j * tx + i) * 256;
        for (let v = 0; v < 256; v++) {
          cdf += hist[v] + add;
          luts[base + v] = Math.min(255, Math.round(cdf * 255 / area));
        }
      }
      const out = new Uint8Array(w * h);
      for (let y = 0; y < h; y++) {
        let fy = (y + 0.5) / th - 0.5, j0 = Math.floor(fy), ay = fy - j0;
        let j1 = j0 + 1;
        if (j0 < 0) { j0 = 0; ay = 0; } if (j1 > ty - 1) j1 = ty - 1;
        for (let x = 0; x < w; x++) {
          let fx = (x + 0.5) / tw - 0.5, i0 = Math.floor(fx), ax = fx - i0;
          let i1 = i0 + 1;
          if (i0 < 0) { i0 = 0; ax = 0; } if (i1 > tx - 1) i1 = tx - 1;
          const v = Y[y * w + x];
          const a = luts[(j0 * tx + i0) * 256 + v], b = luts[(j0 * tx + i1) * 256 + v];
          const c = luts[(j1 * tx + i0) * 256 + v], d = luts[(j1 * tx + i1) * 256 + v];
          out[y * w + x] = ((a * (1 - ax) + b * ax) * (1 - ay) + (c * (1 - ax) + d * ax) * ay + 0.5) | 0;
        }
      }
      return out;
    }

    // frame: {data, width, height}; motion: full-res similarity or null.
    // Returns RGBA Uint8ClampedArray (reused between calls).
    apply(frame, motion) {
      const w = frame.width, h = frame.height, n = w * h, src = frame.data;
      if (!this.out || this.out.length !== 4 * n) this.out = new Uint8ClampedArray(4 * n);
      const out = this.out;
      let R, G, B, stride;           // read colour from acc (3/px) or src (4/px)
      if (this.denoise) { this._temporal(src, w, h, motion); R = this.acc; stride = 3; }
      else { this.acc = null; R = src; stride = 4; }

      // white balance gains (grey world over mid-tones)
      let gr = 1, gg = 1, gb = 1;
      if (this.wb) {
        let sr = 0, sg = 0, sb = 0, c = 0;
        for (let i = 0; i < n; i += 37) {
          const o = i * stride, r = R[o], g = R[o + 1], b = R[o + 2], l = (r + g + b) / 3;
          if (l > 20 && l < 235) { sr += r; sg += g; sb += b; c++; }
        }
        if (c > 50) {
          const m = (sr + sg + sb) / 3 / c, cl = v => Math.min(1.6, Math.max(0.6, v));
          const g3 = [cl(m / (sr / c)), cl(m / (sg / c)), cl(m / (sb / c))];
          this.gains = this.gains ? this.gains.map((v, i) => 0.9 * v + 0.1 * g3[i]) : g3;
        }
        if (this.gains) [gr, gg, gb] = this.gains;
      }

      // luminance after white balance
      if (!this.Y || this.Y.length !== n) { this.Y = new Uint8Array(n); this.Yf = new Float32Array(n); }
      const Y = this.Y;
      for (let i = 0; i < n; i++) {
        const o = i * stride;
        const v = 0.299 * R[o] * gr + 0.587 * R[o + 1] * gg + 0.114 * R[o + 2] * gb;
        Y[i] = v > 255 ? 255 : v;
      }
      let Y2 = Y;
      if (this.contrast) {
        Y2 = Enhancer.clahe(Y, w, h, this.contrast === 1 ? 2.0 : 3.5);
        // CLAHE lifts blacks and dims whites: stretch back, smoothed over time.
        const hist = new Uint32Array(256);
        let c = 0;
        for (let i = 0; i < n; i += 7) { hist[Y2[i]]++; c++; }
        let lo = 0, hi = 255, acc = 0;
        for (let v = 0; v < 256; v++) { acc += hist[v]; if (acc >= 0.01 * c) { lo = v; break; } }
        acc = 0;
        for (let v = 255; v >= 0; v--) { acc += hist[v]; if (acc >= 0.003 * c) { hi = v; break; } }
        this.levels = this.levels ? [0.85 * this.levels[0] + 0.15 * lo, 0.85 * this.levels[1] + 0.15 * hi] : [lo, hi];
        [lo, hi] = this.levels;
        if (hi - lo > 40) {
          const s = 255 / (hi - lo);
          for (let i = 0; i < n; i++) { const v = (Y2[i] - lo) * s; Y2[i] = v < 0 ? 0 : v > 255 ? 255 : v; }
        }
      }
      // sharpening detail from the new luminance
      const Yf = this.Yf;
      for (let i = 0; i < n; i++) Yf[i] = Y2[i];
      let amount = 0, blur = null, amount2 = 0, blur2 = null;
      if (this.sharpen) {
        amount = [0, 0.6, 1.2, 1.0][this.sharpen];
        blur = boxBlur(boxBlur(new Img(w, h, Yf), 1), 1).d;
        if (this.sharpen === 3) {     // focus boost: add a wider band too
          amount2 = 1.2;
          blur2 = boxBlur(boxBlur(new Img(w, h, Yf), 3), 3).d;
        }
      }
      const chroma = this.contrast ? 1.25 : 1.0;
      for (let i = 0; i < n; i++) {
        const o = i * stride, q = 4 * i, y0 = Y[i] || 1, y1 = Y2[i];
        let r = y1 / y0; if (r > 4) r = 4;
        let det = 0;
        if (blur) det = amount * (y1 - blur[i]);
        if (blur2) det += amount2 * (blur[i] - blur2[i]);
        const cr = R[o] * gr * r, cg = R[o + 1] * gg * r, cb = R[o + 2] * gb * r;
        out[q] = y1 + (cr - y1) * chroma + det;
        out[q + 1] = y1 + (cg - y1) * chroma + det;
        out[q + 2] = y1 + (cb - y1) * chroma + det;
        out[q + 3] = 255;
      }
      return out;
    }
  }

  const api = { RotationTracker, Enhancer, ShiftStabilizer, wrapDeg, sim, compose, invert, simAngle };
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.Vision = api;
})(typeof self !== 'undefined' ? self : this);
