#!/usr/bin/env node
/*
 * Deterministic MP4 render of the 3D replay viewer.
 *
 *   node viewer/tools/render_video.js [storyboard.json] [--out build/video/replay.mp4]
 *        [--width 1920 --height 1080 --fps 30] [--data data/flight.json] [--scale 7] [--zoom 1] [--preview]
 *
 * Serves viewer/ on a local port, opens it headless with ?render=1 (no animation loop), then for
 * every output frame sets the replay time, advances the scene by exactly 1/fps and pipes a
 * screenshot to ffmpeg (H.264, yuv420p).  The storyboard is a list of shots:
 *
 *   { "from": 250, "to": 450, "speed": 8, "cam": "chase", "replay": 1,
 *     "caption": "...", "card": ["Title", "text"], "hold": 3 }
 *
 * "hold" (seconds) keeps the time still (title/end cards).  Requires Node, the `playwright`
 * package with its Chromium, and ffmpeg on PATH.
 */
"use strict";
const http = require("http");
const fs = require("fs");
const path = require("path");
const { spawn } = require("child_process");
const { chromium } = require("playwright");

const ROOT = path.resolve(__dirname, "..");
const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const storyPath = args.find(a => a.endsWith(".json") && !args[args.indexOf(a) - 1]?.startsWith("--")) || path.join(__dirname, "storyboard.json");
const OUT = path.resolve(opt("--out", "build/video/replay.mp4"));
const W = Number(opt("--width", 1920)), H = Number(opt("--height", 1080)), FPS = Number(opt("--fps", 30));
const DATA = opt("--data", "data/flight.json");
const SCALE = opt("--scale", 7), ZOOM = opt("--zoom", 1);
const PREVIEW = args.includes("--preview"); // 1 frame per shot as PNG, no video

const TYPES = { ".html": "text/html", ".js": "text/javascript", ".json": "application/json", ".css": "text/css" };
function serve() {
  return new Promise(res => {
    const srv = http.createServer((q, r) => {
      const f = path.join(ROOT, decodeURIComponent(q.url.split("?")[0]));
      if (!f.startsWith(ROOT)) { r.writeHead(403); r.end(); return; }
      fs.readFile(f, (e, d) => {
        if (e) { r.writeHead(404); r.end(); return; }
        r.writeHead(200, { "Content-Type": TYPES[path.extname(f)] || "application/octet-stream" }); r.end(d);
      });
    });
    srv.listen(0, "127.0.0.1", () => res(srv));
  });
}

(async () => {
  const story = JSON.parse(fs.readFileSync(storyPath, "utf8"));
  const srv = await serve();
  const port = srv.address().port;
  const browser = await chromium.launch({ args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
  const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
  page.on("pageerror", e => console.error("page error:", e.message));
  await page.goto(`http://127.0.0.1:${port}/index.html?render=1&scale=${SCALE}&zoom=${ZOOM}&data=${encodeURIComponent(DATA)}`);
  await page.waitForFunction(() => window.replayViewer && window.replayViewer.ready, null, { timeout: 120000 });

  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  let ff = null;
  if (!PREVIEW) {
    ff = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", String(FPS), "-c:v", "mjpeg", "-i", "-",
      "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT], { stdio: ["pipe", "inherit", "inherit"] });
  }
  const dtw = 1 / FPS;
  let n = 0;
  const t0 = Date.now();
  for (const [k, shot] of story.entries()) {
    await page.evaluate(s => {
      const v = window.replayViewer;
      if (s.replay !== undefined) v.replay = s.replay;
      v.setCam(s.cam || "chase");
      v.caption(s.caption || "");
      v.card(...(s.card || [""]));
      v.hidePanels(!!s.card);
      if (s.hero) v.hero(true, s.az);
    }, shot);
    const frames = shot.hold ? Math.round(shot.hold * FPS) : Math.round((shot.to - shot.from) / shot.speed * FPS);
    // settle the camera on the first frame of a shot
    await page.evaluate(s => { const v = window.replayViewer; for (let i = 0; i < 45; i++) { v.setTime(s.from - (45 - i) / 30 * (s.speed || 1)); v.frame(1 / 30); } }, shot);
    const last = PREVIEW ? 1 : frames;
    for (let f = 0; f < last; f++) {
      const tt = shot.hold ? shot.from + (shot.drift || 0) * f / FPS : shot.from + f * dtw * shot.speed;
      await page.evaluate(([tt, dtw]) => { const v = window.replayViewer; v.setTime(tt); v.frame(dtw); }, [tt, dtw]);
      if (PREVIEW) { await page.screenshot({ path: OUT.replace(/\.mp4$/, `_shot${k}.png`) }); continue; }
      const buf = await page.screenshot({ type: "jpeg", quality: 92 });
      if (!ff.stdin.write(buf)) await new Promise(r => ff.stdin.once("drain", r));
      n++;
      if (n % 150 === 0) console.log(`${n} frames, ${((Date.now() - t0) / n).toFixed(0)} ms/frame`);
    }
  }
  if (ff) { ff.stdin.end(); await new Promise(r => ff.on("close", r)); }
  await browser.close(); srv.close();
  console.log(PREVIEW ? "preview frames written" : `written ${OUT} (${n} frames, ${(n / FPS).toFixed(1)} s)`);
})().catch(e => { console.error(e); process.exit(1); });
