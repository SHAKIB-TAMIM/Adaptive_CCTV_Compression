// Playback of what the nodes recorded (recording policy v2).
//
// A node writes recordings/<camera>/segments.jsonl: one line per video file of
// its stream and one per event clip (events/<id>/archive.mp4) that holds the
// time in between. The dashboard's player asks for pictures, so a day is listed
// as picture names in the order of time, and the pictures of the ten seconds
// around a requested one are decoded at once and kept for a while. Days that
// only have saved preview pictures (recordings/<camera>/<date>/frames) are
// listed as before.
const fs = require("fs");
const os = require("os");
const path = require("path");
const { execFile } = require("child_process");

const PER_S = 5;                 // decoded pictures per second of video
const WINDOW_S = 10;
const MAX_LISTED = 20000;        // pictures of one day; a longer day is listed more sparsely
const MAX_WINDOWS = 24;          // decoded windows kept on disk
const MAX_WIDTH = 960;
const DATE = /^\d{4}-\d{2}-\d{2}$/;
const NAME = /^\d{2}-\d{2}-\d{2}_([a-z]+)_([A-Za-z0-9_-]+)~(\d+)\.jpg$/;

const two = (n) => String(n).padStart(2, "0");
const dateOf = (t) => { const d = new Date(t * 1000); return `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}`; };
const timeOf = (t) => { const d = new Date(t * 1000); return `${two(d.getHours())}-${two(d.getMinutes())}-${two(d.getSeconds())}`; };

module.exports = function playback(recordingsDir, eventsDir) {
  const cache = fs.mkdtempSync(path.join(os.tmpdir(), "cctv_playback_"));
  const windows = new Map();     // "camera/source/window" -> promise of its directory
  process.on("exit", () => fs.rmSync(cache, { recursive: true, force: true }));

  /** The video parts of a camera that still exist, oldest first. */
  function parts(camera) {
    const file = path.join(recordingsDir, camera, "segments.jsonl");
    if (!fs.existsSync(file)) return [];
    const out = [];
    for (const line of fs.readFileSync(file, "utf8").split("\n")) {
      let s;
      try { s = JSON.parse(line); } catch (e) { continue; }        // a line being written
      if (s.file) {
        const video = path.join(recordingsDir, camera, path.basename(s.file));
        if (fs.existsSync(video)) {
          out.push({ id: path.basename(s.file, ".mp4"), state: s.state, video, from: 0, seconds: s.frames / s.fps, t: s.t_first });
        }
      } else if (s.archive) {
        const dir = path.join(eventsDir, path.basename(s.archive));
        const video = path.join(dir, "archive.mp4");
        try {
          const ev = JSON.parse(fs.readFileSync(path.join(dir, "event.json"), "utf8"));
          // the clip starts with the seconds before the onset, which the stream shows too
          out.push({ id: path.basename(s.archive), state: "event", video, from: (ev.frames.pre || 0) / ev.fps_nominal,
            seconds: s.frames / ev.fps_nominal, t: s.t_first });
        } catch (e) { /* the event was deleted */ }
      }
    }
    return out.filter((p) => p.t && fs.existsSync(p.video));
  }

  function cameras() {
    if (!fs.existsSync(recordingsDir)) return {};
    const out = {};
    for (const camera of fs.readdirSync(recordingsDir)) {
      const dir = path.join(recordingsDir, camera);
      if (DATE.test(camera) || !fs.statSync(dir).isDirectory()) continue;
      const days = new Set(fs.readdirSync(dir).filter((d) => DATE.test(d)));
      parts(camera).forEach((p) => days.add(dateOf(p.t)));
      if (days.size) out[camera] = [...days].sort();
    }
    return out;
  }

  function list(camera, date) {
    const day = parts(camera).filter((p) => dateOf(p.t) === date).sort((a, b) => a.t - b.t);
    const total = day.reduce((a, p) => a + p.seconds, 0);
    const step = Math.max(1000 / PER_S, (1000 * total) / MAX_LISTED);
    const names = [];
    for (const p of day) {
      for (let ms = 0; ms < p.seconds * 1000 - 1; ms += step) {
        names.push(`${timeOf(p.t + ms / 1000)}_${p.state}_${p.id}~${Math.round(p.from * 1000 + ms)}.jpg`);
      }
    }
    if (names.length) return names;
    const frames = path.join(recordingsDir, camera, date, "frames");
    return fs.existsSync(frames) ? fs.readdirSync(frames).filter((f) => f.endsWith(".jpg")).sort() : [];
  }

  function decode(video, start, dir) {
    return new Promise((resolve, reject) => {
      fs.mkdirSync(dir, { recursive: true });
      const args = ["-v", "error", "-ss", String(start), "-t", String(WINDOW_S), "-i", video, "-vf",
        `fps=${PER_S}:round=near,scale='min(${MAX_WIDTH},iw)':-2`, "-q:v", "4", path.join(dir, "%04d.jpg")];
      execFile("ffmpeg", args, { timeout: 60000 }, (err) => (err ? reject(err) : resolve(dir)));
    });
  }

  function windowOf(camera, part, w) {
    const key = `${camera}/${part.id}/${w}`;
    if (!windows.has(key)) {
      while (windows.size >= MAX_WINDOWS) {
        const [old, dir] = windows.entries().next().value;
        windows.delete(old);
        dir.then((d) => fs.rmSync(d, { recursive: true, force: true })).catch(() => {});
      }
      windows.set(key, decode(part.video, w * WINDOW_S, path.join(cache, camera, part.id, String(w))));
      windows.get(key).catch(() => windows.delete(key));
    }
    return windows.get(key);
  }

  /** Path of one picture's file, or null. */
  async function picture(camera, date, name) {
    const m = NAME.exec(name);
    if (!m) {
      const file = path.join(recordingsDir, camera, date, "frames", path.basename(name));
      return fs.existsSync(file) ? file : null;
    }
    const part = parts(camera).find((p) => p.id === m[2]);
    if (!part) return null;
    const s = Number(m[3]) / 1000, w = Math.floor(s / WINDOW_S);
    const dir = await windowOf(camera, part, w);
    if (s - w * WINDOW_S > WINDOW_S / 2 && (w + 1) * WINDOW_S < part.from + part.seconds) {
      windowOf(camera, part, w + 1).catch(() => {});              // the player gets there next
    }
    const have = fs.readdirSync(dir).length;
    if (!have) return null;
    const k = Math.min(have, 1 + Math.round((s - w * WINDOW_S) * PER_S));
    return path.join(dir, `${String(k).padStart(4, "0")}.jpg`);
  }

  const ok = (camera, date) => /^[A-Za-z0-9_-]+$/.test(camera) && DATE.test(date);
  return { cameras, list: (c, d) => (ok(c, d) ? list(c, d) : []), picture: async (c, d, n) => (ok(c, d) ? picture(c, d, n) : null) };
};
