const fs = require("fs");
const path = require("path");

// Preview pictures of cameras whose node does not record by itself. A node that
// records (start.sh, --record-dir) stores its own video in
// recordings/<camera>/ (segments.jsonl, see playback.js) and nothing is saved here:
// one JPEG per frame was about 60 GB a day for one camera.
const RECORDINGS_DIR = process.env.CCTV_RECORD_DIR || path.join(__dirname, "recordings");
const RETENTION_DAYS = Number(process.env.RETENTION_DAYS || 7);
const SAVE_EVERY_MS = 1000;
const lastSaved = {};          // camera -> time of the last saved picture
const DATE = /^\d{4}-\d{2}-\d{2}$/;

function ensureDir(dir) {
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
}

/** Add one item to a JSON array on disk without reading it. */
function appendToArray(file, item) {
  const text = JSON.stringify(item);
  if (!fs.existsSync(file) || fs.statSync(file).size < 4) {
    fs.writeFileSync(file, `[\n${text}\n]`);
    return;
  }
  const fd = fs.openSync(file, "r+");
  try {
    fs.writeSync(fd, `,\n${text}\n]`, fs.fstatSync(fd).size - 2);   // over the closing "\n]"
  } finally {
    fs.closeSync(fd);
  }
}

function saveFrame(msg) {
  if (msg.recorded || !msg.vis_frame) return;
  const cameraId = String(msg.camera_id || "camera_0").replace(/[^A-Za-z0-9_-]/g, "_");
  const now = msg.timestamp * 1000;
  if (Math.abs(now - (lastSaved[cameraId] || 0)) < SAVE_EVERY_MS) return;
  lastSaved[cameraId] = now;

  const date = new Date(now).toISOString().slice(0, 10);
  const baseDir = path.join(RECORDINGS_DIR, cameraId, date);
  const frameDir = path.join(baseDir, "frames");
  ensureDir(frameDir);

  const frameId = msg.frame_id.toString().padStart(8, "0");
  fs.writeFileSync(
    path.join(frameDir, `frame_${frameId}.jpg`),
    Buffer.from(msg.vis_frame, "base64")
  );

  // per-camera per-date metadata
  appendToArray(path.join(baseDir, "meta.json"), {
    camera_id: cameraId,
    frame_id: msg.frame_id,
    timestamp: msg.timestamp,
    state: msg.state || "normal",
    risk: msg.risk || 0,
    rois: (msg.rois || []).map(r => r.bbox),
    orig_w: msg.orig_w,
    orig_h: msg.orig_h,
    gop_size: msg.gop_size,
    res_w: msg.res_w,
    res_h: msg.res_h,
  });
}

/** Deletes preview pictures older than RETENTION_DAYS: recordings/<camera>/<date>/
 *  only. Anything else in there (video of the nodes, older layouts) is not ours. */
function purgeOldRecordings() {
  if (!fs.existsSync(RECORDINGS_DIR)) return;
  const cutoff = Date.now() - RETENTION_DAYS * 86400 * 1000;

  for (const camDir of fs.readdirSync(RECORDINGS_DIR)) {
    const camPath = path.join(RECORDINGS_DIR, camDir);
    if (DATE.test(camDir) || !fs.statSync(camPath).isDirectory()) continue;
    for (const dateDir of fs.readdirSync(camPath)) {
      const datePath = path.join(camPath, dateDir);
      if (!DATE.test(dateDir) || !fs.statSync(datePath).isDirectory()) continue;
      if (new Date(dateDir + "T00:00:00Z").getTime() < cutoff) {
        fs.rmSync(datePath, { recursive: true, force: true });
        console.log(`[retention] Purged old previews: ${camDir}/${dateDir}`);
      }
    }
    if (fs.readdirSync(camPath).length === 0) {
      fs.rmdirSync(camPath);
    }
  }
}

module.exports = { saveFrame, purgeOldRecordings, appendToArray, RECORDINGS_DIR };
