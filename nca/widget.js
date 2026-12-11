// The growing name on the resume copy: the same rule as nca/header/index.html
// (perception = identity + Sobel x + Sobel y per channel, then a 1x1 MLP,
// random half of the pixels updated each step, state clipped to [-clamp, clamp],
// a pixel lives only next to a pixel with alpha > 0.1). Grows from one pixel
// on every page load. Moving the pointer over it erases (a mouse needs no
// button; a finger drags); the hole grows back. Clicking it copies the name to
// the clipboard and wipes the hidden channels (4-31; colour and alpha stay), so
// the name flushes green and rebuilds itself. Rules trained with --pos
// (W.pos = 7) also read 7 fixed numbers per column saying how far across the
// name it is (pos_features in train_header.py), appended after the perception.
"use strict";
{
  // The page adds class nca-on to <html> as soon as the canvas is parsed (nca.css
  // then shows the canvas and hides the text name); without JavaScript the
  // text name stays. If anything here fails, nca-on comes off and the text is back.
  const cv = document.getElementById("nca-name");
  const fail = e => { console.error(e); document.documentElement.classList.remove("nca-on"); };
  if (!cv || typeof tf === "undefined" || typeof W === "undefined") fail(new Error("growing name: canvas, TF.js or weights missing"));
  else start();
  function start() {
  const H = W.H, Wd = W.W, CH = W.ch, HID = W.hid, POS = W.pos || 0, STEPS_PER_FRAME = 2.5, BRUSH = 9;   // fractional: frames alternate 2 and 3 steps
  // The rule draws the dark theme: name #89b482 on background #282828. For each
  // pixel and colour channel, "ink" says how far the drawn colour sits from that
  // background towards that name colour (0 = background, 1 = name). The page shows
  // the pixel as  background + ink * (heading colour - background), using the
  // page's current colours, read each frame. The canvas does not paint the
  // background itself: a pixel's opacity is its largest ink, and its colour is
  // chosen so that, laid over the page, it gives exactly that blend. Plain card
  // pixels (ink about 0) are therefore see-through, and the page's own background
  // shows around the letters at every moment of the site's 0.3 s theme fade, so
  // no edge can appear around the name.
  const DBG = [40, 40, 40].map(v => v / 255), DFG = [137, 180, 130].map(v => v / 255);
  const DIR = DFG.map((f, i) => f - DBG[i]);
  const rgbOf = c => (c.match(/[\d.]+/g) || []).slice(0, 3).map(Number);
  const pageColours = () => {                                // [background, heading], 0-1
    const bg = rgbOf(getComputedStyle(document.body).backgroundColor);
    const fg = rgbOf(getComputedStyle(cv.parentElement).color);
    if (bg.length < 3 || fg.length < 3) return [DBG, DFG];  // unreadable colour: draw as trained
    return [bg.map(v => v / 255), fg.map(v => v / 255)];
  };

  async function main() {
    // no WebGL: show the text name (the CPU backend would take seconds per step)
    if (!(await tf.setBackend("webgl"))) throw new Error("growing name: WebGL not available");
    await tf.ready();
    cv.width = Wd; cv.height = H;
    const sx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]].map(r => r.map(v => v / 8));
    const k = [[[0, 0, 0], [0, 1, 0], [0, 0, 0]], sx, sx[0].map((_, j) => sx.map(r => r[j]))];
    const filt = [];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let c = 0; c < CH; c++) for (let m = 0; m < 3; m++)
      filt.push(k[m][i][j]);
    const kern = tf.tensor4d(filt, [3, 3, CH, 3]);
    // weights: nested arrays (playground weights.js) or base64 float32 (the site's, 5x smaller)
    const flat = k => {
      const v = W[k];
      if (typeof v !== "string") return v.flat(3);
      const b = atob(v), u = new Uint8Array(b.length);
      for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i);
      return new Float32Array(u.buffer);
    };
    const w1 = tf.tensor2d(flat("w1.weight"), [HID, 3 * CH + POS]).transpose();
    let pe = null;                                       // [H * Wd, POS], same in every row
    if (POS) {
      const f = [];
      for (let i = 0; i < H; i++) for (let j = 0; j < Wd; j++) {
        const u = (j - Wd / 2) / (Wd / 2);
        f.push(u);
        for (const q of [1, 2, 4]) f.push(Math.sin(Math.PI * q * u), Math.cos(Math.PI * q * u));
      }
      pe = tf.tensor2d(f, [H * Wd, POS]);
    }
    const b1 = tf.tensor1d(flat("w1.bias"));
    const w2 = tf.tensor2d(flat("w2.weight"), [CH, HID]).transpose();
    const alive = s => tf.maxPool(s.slice([0, 0, 0, 3], [1, H, Wd, 1]), 3, 1, "same").greater(0.1);
    const yy = tf.range(0, H).reshape([1, H, 1, 1]), xx = tf.range(0, Wd).reshape([1, 1, Wd, 1]);

    let x, stepCount = 0, justSeeded = true;
    const reset = () => {
      const a = new Float32Array(H * Wd * CH);
      for (let c = 3; c < CH; c++) a[((H >> 1) * Wd + (Wd >> 1)) * CH + c] = 1;
      if (x) x.dispose();
      x = tf.tensor4d(a, [1, H, Wd, CH]); stepCount = 0; justSeeded = true;
    };
    const step = (fire = 0.5) => {
      const nx = tf.tidy(() => {
        const pre = alive(x);
        let p = tf.depthwiseConv2d(x, kern, 1, "same").reshape([H * Wd, 3 * CH]);
        if (POS) p = tf.concat([p, pe], 1);
        let dx = tf.relu(p.matMul(w1).add(b1)).matMul(w2).reshape([1, H, Wd, CH]);
        if (fire < 1) dx = dx.mul(tf.randomUniform([1, H, Wd, 1]).less(fire).cast("float32"));
        let y = x.add(dx);
        if (W.clamp) y = y.clipByValue(-W.clamp, W.clamp);
        return y.mul(pre.logicalAnd(alive(y)).cast("float32"));
      });
      x.dispose(); x = nx;
    };
    // erase every pixel within BRUSH of the segment (x0, y0)-(x1, y1), so a fast
    // pointer leaves a continuous track instead of separate dots
    const cut = (x0, y0, x1, y1) => {
      const dx = x1 - x0, dy = y1 - y0, len2 = dx * dx + dy * dy;
      const nx = tf.tidy(() => {
        const t = len2 > 0 ? xx.sub(x0).mul(dx).add(yy.sub(y0).mul(dy)).div(len2).clipByValue(0, 1) : tf.zeros([1, 1, 1, 1]);
        const d2 = xx.sub(t.mul(dx).add(x0)).square().add(yy.sub(t.mul(dy).add(y0)).square());
        return x.mul(d2.greater(BRUSH * BRUSH).cast("float32"));
      });
      x.dispose(); x = nx;
    };
    const keepVisible = tf.tensor1d(Array.from({ length: CH }, (_, c) => (c < 4 ? 1 : 0)));
    const wipeHidden = () => {
      const nx = tf.tidy(() => x.mul(keepVisible));
      x.dispose(); x = nx;
    };
    const copyName = () => {
      const name = document.querySelector(".nca-text").textContent;
      const fallback = () => {                             // older browsers, or no clipboard permission
        const ta = document.createElement("textarea");
        ta.value = name; ta.style.position = "fixed"; ta.style.opacity = "0";
        document.body.appendChild(ta); ta.select();
        try { document.execCommand("copy"); } catch (e) { console.error(e); }
        ta.remove();
      };
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(name).catch(fallback);
      else fallback();
    };
    const render = async () => {
      const img = tf.tidy(() => {
        const s = x.slice([0, 0, 0, 0], [1, H, Wd, 4]).squeeze([0]);
        const a = s.slice([0, 0, 3], [H, Wd, 1]).clipByValue(0, 1);
        const rgb = s.slice([0, 0, 0], [H, Wd, 3]).div(a.maximum(0.1)).clipByValue(0, 1);   // stored colour is premultiplied
        const shown = a.sub(0.3).mul(2.5).clipByValue(0, 1);   // hide the faint specks outside the card (alpha < 0.3)
        const [bg, fg] = pageColours().map(c => tf.tensor1d(c));
        const ink = rgb.sub(tf.tensor1d(DBG)).div(tf.tensor1d(DIR));          // per channel
        const op = ink.max(2, true).clipByValue(0, 1);                         // the pixel's opacity
        const col = bg.add(ink.div(op.maximum(1e-3)).mul(fg.sub(bg))).clipByValue(0, 1);
        return tf.concat([col, shown.mul(op)], 2);
      });
      await tf.browser.toPixels(img, cv);
      img.dispose();
    };

    // erase under the pointer: a mouse or pen just hovering, a finger while touching
    let last = null, moved = 0;
    const world = e => {
      const r = cv.getBoundingClientRect();
      return [(e.clientX - r.left) / r.width * Wd, (e.clientY - r.top) / r.height * H];
    };
    cv.addEventListener("pointermove", e => {
      const p = world(e);
      if (last) { cut(last[0], last[1], p[0], p[1]); moved += Math.hypot(p[0] - last[0], p[1] - last[1]); }
      else cut(p[0], p[1], p[0], p[1]);
      last = p;
    });
    cv.addEventListener("pointerdown", e => { last = world(e); moved = 0; });
    cv.addEventListener("pointerleave", () => { last = null; });
    cv.addEventListener("pointercancel", () => { last = null; });
    // click (or tap): copy the name, wipe the hidden channels; a finger drag
    // longer than one brush width is an erase, not a tap
    cv.addEventListener("click", e => {
      if (e.pointerType === "touch" && moved > BRUSH) return;
      copyName();
      wipeHidden();
    });

    reset();
    let busy = false, paused = false, owed = 0, onScreen = true;
    // stop computing while the name is scrolled out of view (hidden tabs already stop)
    if ("IntersectionObserver" in window)
      new IntersectionObserver(es => { onScreen = es[es.length - 1].isIntersecting; }).observe(cv);
    const frame = async () => {
      if (!busy && !paused && onScreen) {
        busy = true;
        owed += STEPS_PER_FRAME;
        for (; owed >= 1; owed--) { step(); stepCount++; }
        if (justSeeded && stepCount >= 20) {               // about 1 start in 16 dies at once: start again
          justSeeded = false;
          const m = tf.tidy(() => x.slice([0, 0, 0, 3], [1, H, Wd, 1]).max());
          const ok = (await m.data())[0] > 0.1; m.dispose();
          if (!ok) reset();
        }
        await render();
        busy = false;
      }
      requestAnimationFrame(frame);
    };
    // test(n): stop the animation, run n steps from a seed with every pixel
    // firing, return the state (shot.mjs compares it with torch's ref.bin)
    const test = async n => {
      paused = true;
      while (busy) await new Promise(r => setTimeout(r, 20));
      reset();
      for (let i = 0; i < n; i++) step(1.0);
      const d = Array.from(await x.data());
      paused = false;
      return d;
    };
    window.NCA_RESUME = { get x() { return x; }, get steps() { return stepCount; }, reset, test, wipeHidden };
    requestAnimationFrame(frame);
  }
  main().catch(fail);
  }
}
