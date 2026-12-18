// Run: npm test (in server/). Needs ffmpeg with libx264. Uses a temp dir.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { execFileSync } = require("child_process");

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "playback_test_"));
const rec = path.join(tmp, "recordings"), events = path.join(tmp, "events");
process.env.CCTV_RECORD_DIR = rec;
process.env.CCTV_EVENT_DIR = events;
const { saveFrame, purgeOldRecordings, appendToArray } = require("./storage");
const playback = require("./playback")(rec, events);
test.after(() => fs.rmSync(tmp, { recursive: true, force: true }));

/** A video that is one colour: each part can be told apart in the pictures. */
function video(file, seconds, fps, colour, size = "320x240") {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", `color=${colour}:s=${size}:r=${fps}:d=${seconds}`,
    "-c:v", "libx264", "-pix_fmt", "yuv420p", file]);
  return Math.round(seconds * fps);
}

function brightness(jpg) {
  const raw = execFileSync("ffmpeg", ["-v", "error", "-i", jpg, "-vf", "scale=1:1", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]);
  return raw[1];
}

const t0 = new Date(2026, 11, 17, 10, 0, 0).getTime() / 1000;         // local time
const line = (o) => JSON.stringify(o) + "\n";

test("a day of a recording node: stream, event clip, stream", async () => {
  const cam = path.join(rec, "gate_1");
  const a = video(path.join(cam, "seg_000000_normal.mp4"), 24, 2, "0x333333");
  const clip = video(path.join(events, "event_5_gate_1", "archive.mp4"), 15, 15, "white");
  const b = video(path.join(cam, "seg_000001_alert.mp4"), 8, 15, "0x808080");
  fs.writeFileSync(path.join(events, "event_5_gate_1", "event.json"),
    JSON.stringify({ fps_nominal: 15, frames: { pre: 75, post: 150 } }));          // 5 s before the onset
  fs.writeFileSync(path.join(cam, "segments.jsonl"),
    line({ file: "seg_000000_normal.mp4", state: "normal", frames: a, fps: 2, t_first: t0 }) +
    line({ file: null, archive: "event_5_gate_1", state: "event", frames: 150, t_first: t0 + 24 }) +
    line({ file: "seg_000001_alert.mp4", state: "alert", frames: b, fps: 15, t_first: t0 + 34 }) +
    line({ file: "seg_000002_alert.mp4", state: "alert", frames: 9, fps: 15, t_first: t0 + 42 }) +   // deleted
    line({ file: null, state: "deleted", deleted: ["seg_000002_alert.mp4"], t_first: t0 + 50 }) + '{"file": "seg_0000');
  assert.equal(clip, 225);
  assert.deepEqual(playback.cameras(), { gate_1: ["2026-12-17"] });
  const names = playback.list("gate_1", "2026-12-17");
  assert.equal(names.length, (24 + 10 + 8) * 5);
  const times = names.map((n) => n.slice(0, 8));
  assert.deepEqual(times, [...times].sort());
  assert.equal(names[0].slice(0, 15), "10-00-00_normal");
  const want = { normal: 51, event: 255, alert: 128 };                 // the clip from its onset, not from its start
  for (const n of [names[0], names[119], names[120], names[169], names[170], names[209]]) {
    const file = await playback.picture("gate_1", "2026-12-17", n);
    assert.ok(Math.abs(brightness(file) - want[n.split("_")[1]]) < 8, `${n}: ${brightness(file)}`);
  }
  assert.equal(await playback.picture("gate_1", "2026-12-17", "10-00-00_alert_seg_999999_alert~0.jpg"), null);
});

test("names from outside cannot leave the folders", async () => {
  fs.writeFileSync(path.join(tmp, "secret.jpg"), "x");
  assert.deepEqual(playback.list("../recordings", "2026-12-17"), []);
  assert.deepEqual(playback.list("gate_1", "../../x"), []);
  for (const n of ["../../../../secret.jpg", "..%2fsecret.jpg", "/etc/passwd"]) {
    assert.equal(await playback.picture("gate_1", "2026-12-17", n), null);
  }
  assert.equal(await playback.picture("..", "2026-12-17", "secret.jpg"), null);
});

test("previews: one a second, none for a camera that records itself", () => {
  const msg = (cam, k, extra) => ({ camera_id: cam, frame_id: k, timestamp: t0 + k / 15, vis_frame: "eHh4", rois: [{ bbox: [1, 2, 3, 4] }], ...extra });
  for (let k = 0; k < 45; k++) {
    saveFrame(msg("porch", k));
    saveFrame(msg("gate_2", k, { recorded: true }));
  }
  const day = path.join(rec, "porch", fs.readdirSync(path.join(rec, "porch"))[0]);
  assert.equal(fs.readdirSync(path.join(day, "frames")).length, 3);
  assert.equal(JSON.parse(fs.readFileSync(path.join(day, "meta.json"))).length, 3);
  assert.ok(!fs.existsSync(path.join(rec, "gate_2")));
  assert.equal(playback.list("porch", path.basename(day)).length, 3);
});

test("a list on disk grows without being read", () => {
  const f = path.join(tmp, "list.json");
  for (let i = 0; i < 3; i++) appendToArray(f, { i });
  assert.deepEqual(JSON.parse(fs.readFileSync(f)), [{ i: 0 }, { i: 1 }, { i: 2 }]);
  fs.writeFileSync(f, JSON.stringify([{ old: 1 }], null, 2));                       // as older versions wrote it
  appendToArray(f, { i: 1 });
  assert.deepEqual(JSON.parse(fs.readFileSync(f)), [{ old: 1 }, { i: 1 }]);
});

test("clean-up deletes old previews and nothing else", () => {
  const keep = [path.join(rec, "2026-01-27", "bg", "frame_1.jpg"), path.join(rec, "gate_1", "seg_000000_normal.mp4"),
    path.join(rec, "gate_1", "notes", "x.txt")];
  const old = path.join(rec, "porch", "2020-01-01", "frames", "frame_1.jpg");
  for (const f of [keep[0], keep[2], old]) {
    fs.mkdirSync(path.dirname(f), { recursive: true });
    fs.writeFileSync(f, "x");
  }
  purgeOldRecordings();
  assert.ok(!fs.existsSync(old));
  keep.forEach((f) => assert.ok(fs.existsSync(f), f));
});
