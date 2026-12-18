// server.js - upgraded with persistent metrics + /sample + /reconstruct + /motion
const express = require('express');
const http = require('http');
const socketio = require('socket.io');
const cors = require('cors');
const path = require('path');
const { spawn, exec } = require('child_process');
const fs = require('fs');
const dgram = require('dgram');

// recordings: preview pictures (storage) and what the nodes recorded (playback)
const { saveFrame, purgeOldRecordings, RECORDINGS_DIR } = require("./storage");
const yaml = require("js-yaml");


const app = express();
app.use(cors());
app.use(express.json({ limit: '100mb' }));
app.use(express.urlencoded({ extended: true, limit: '100mb' }));
app.use(express.static(path.join(__dirname, 'public')));

const server = http.createServer(app);
const io = socketio(server, { cors: { origin: '*' } });



// -------------------- Namespaces --------------------
const STREAM_NS = '/stream';
const VIEW_NS = '/view';
const streamNS = io.of(STREAM_NS);
const viewNS = io.of(VIEW_NS);

// Default namespace: audio events from audio_monitor.py, shown on the dashboard. They are
// not drawn on the heat map: one microphone does not tell where a sound comes from.
io.on('connection', (socket) => {
  socket.on('audio_event', (data) => {
    // Add server timestamp and forward to all dashboard clients
    data.server_ts = Date.now();
    viewNS.emit('audio_event', data);
  });
});

// -------------------- Global Variables --------------------
let socketIoBytes = 0;
let totalClients = 0;

// ── Real PSNR / SSIM cache (populated by /sample endpoint) ──
// Structure: { camera_id -> { psnr, ssim, timestamp } }
const realQualityCache = {};

/**
 * Compute PSNR between two raw pixel Buffer objects of equal size.
 * Buffers must be RGBA (4 bytes per pixel) from sharp.ensureAlpha().raw().
 */
function computePSNR(bufA, bufB) {
  if (!bufA || !bufB || bufA.length !== bufB.length) return null;
  let mse = 0;
  const len = bufA.length;
  for (let i = 0; i < len; i++) {
    const d = bufA[i] - bufB[i];
    mse += d * d;
  }
  mse /= len;
  if (mse === 0) return 100.0;
  return parseFloat((10 * Math.log10((255 * 255) / mse)).toFixed(2));
}

/**
 * Compute a simplified SSIM approximation over luminance channel.
 * Uses a patch-based approach for speed (not full Gaussian-weighted SSIM).
 */
function computeSSIM(bufA, bufB, width, height) {
  if (!bufA || !bufB || !width || !height) return null;
  // Extract Y (luminance) from RGBA: Y = 0.299R + 0.587G + 0.114B
  const n = width * height;
  const yA = new Float32Array(n);
  const yB = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const off = i * 4;
    yA[i] = 0.299 * bufA[off] + 0.587 * bufA[off+1] + 0.114 * bufA[off+2];
    yB[i] = 0.299 * bufB[off] + 0.587 * bufB[off+1] + 0.114 * bufB[off+2];
  }
  // Global mean, variance, covariance (simplified single-window SSIM)
  let muA = 0, muB = 0;
  for (let i = 0; i < n; i++) { muA += yA[i]; muB += yB[i]; }
  muA /= n; muB /= n;
  let varA = 0, varB = 0, cov = 0;
  for (let i = 0; i < n; i++) {
    const da = yA[i] - muA, db = yB[i] - muB;
    varA += da * da; varB += db * db; cov += da * db;
  }
  varA /= n; varB /= n; cov /= n;
  const C1 = (0.01 * 255) ** 2;
  const C2 = (0.03 * 255) ** 2;
  const ssim = ((2*muA*muB + C1) * (2*cov + C2)) /
               ((muA*muA + muB*muB + C1) * (varA + varB + C2));
  return parseFloat(Math.max(0, Math.min(1, ssim)).toFixed(4));
}

/**
 * Given two base64-encoded JPEG images, compute PSNR and SSIM.
 * Returns { psnr, ssim } or { psnr: null, ssim: null } on failure.
 */
async function computeQualityMetrics(origB64, reconB64) {
  try {
    const sharp = require('sharp');
    const origBuf = Buffer.from(origB64, 'base64');
    const reconBuf = Buffer.from(reconB64, 'base64');

    const origMeta = await sharp(origBuf).metadata();
    // Resize recon to match orig dimensions if needed
    const reconResized = sharp(reconBuf).resize(origMeta.width, origMeta.height, { fit: 'fill' });

    const [a, b] = await Promise.all([
      sharp(origBuf).ensureAlpha().raw().toBuffer(),
      reconResized.ensureAlpha().raw().toBuffer(),
    ]);

    const psnr = computePSNR(a, b);
    const ssim = computeSSIM(a, b, origMeta.width, origMeta.height);
    return { psnr, ssim };
  } catch (e) {
    console.error('[quality] compute error:', e.message);
    return { psnr: null, ssim: null };
  }
}

// Camera registry — populated from cameras.yaml, POST /cameras, or auto-registered
let cameras = [];

// Load cameras from config YAML at startup
function loadCamerasFromYaml() {
  const camConfigPath = path.join(__dirname, '..', 'configs', 'cameras.yaml');
  if (fs.existsSync(camConfigPath)) {
    try {
      const doc = yaml.load(fs.readFileSync(camConfigPath, 'utf8'));
      if (doc && Array.isArray(doc.cameras)) {
        cameras = doc.cameras.filter(c => c.enabled !== false).map(c => ({
          ...c,
          status: 'offline',
          last_seen: null,
        }));
        // Start UDP listeners for each camera
        cameras.forEach(c => udpMonitor.addListener(c.udp_port || 1234, c.id));
        console.log(`[cameras] Loaded ${cameras.length} camera(s) from cameras.yaml`);
      }
    } catch (e) {
      console.error('[cameras] Error loading cameras.yaml:', e.message);
    }
  }
  if (cameras.length === 0) {
    // Fallback default
    cameras = [
      { id: "camera_0", name: "Main Entrance", source: "0", udp_port: 1234, status: "offline", profile: "balanced", fps: 15, last_seen: null },
    ];
  }
}
// loadCamerasFromYaml() is called AFTER udpMonitor is instantiated (see below)

// Per-camera UDP byte tracking
let udpMonitors = {};   // camera_id -> { bytes, port }

// Per-camera metrics history (last 300 entries each)
let cameraMetrics = {};  // camera_id -> [snapshot, ...]

// Class to manage multiple UDP listeners (one per camera)
class UdpMonitor {
  constructor() {
    this.sockets = {};   // port -> dgram socket
    this.bytes = {};     // port -> byte count
    this.portToCam = {}; // port -> camera_id
  }

  addListener(port, cameraId) {
    if (this.sockets[port]) {
      this.bytes[port] = 0;
      return;
    }
    const socket = dgram.createSocket('udp4');
    socket.on('message', (msg) => {
      this.bytes[port] = (this.bytes[port] || 0) + msg.length;
      if (this.bytes[port] <= msg.length * 3) {
        console.log(`[UDP] Packet on port ${port} (${cameraId}): ${msg.length}B, total=${this.bytes[port]}B`);
      }
    });
    socket.on('error', (err) => {
      console.error(`[UDP] Error on port ${port} (${cameraId}):`, err.message);
    });
    socket.bind(port, () => {
      console.log(`[UDP] Listening for ${cameraId} H.265 stream on port ${port}`);
    });
    this.sockets[port] = socket;
    this.bytes[port] = 0;
    this.portToCam[port] = cameraId;
  }

  removeListener(port) {
    if (this.sockets[port]) {
      try { this.sockets[port].close(); } catch (e) {}
      delete this.sockets[port];
      delete this.bytes[port];
      delete this.portToCam[port];
    }
  }

  getBytes(port) { return this.bytes[port] || 0; }
  resetBytes(port) { this.bytes[port] = 0; }

  getAllPorts() { return Object.keys(this.sockets).map(Number); }

  stopAll() {
    Object.keys(this.sockets).forEach(port => this.removeListener(Number(port)));
  }
}

const udpMonitor = new UdpMonitor();

// Initialize UDP listeners — cameras loaded from YAML (or fallback)
// Note: loadCamerasFromYaml() already calls udpMonitor.addListener for each camera
loadCamerasFromYaml();

// Timestamp of last user-initiated control message
let lastUserControlTime = 0;
const USER_CONTROL_LOCK_MS = 10000; // don't auto-override user controls for 10s

// User-controlled settings (preserved so auto-bandwidth doesn't override them)
let userControl = {
  privacy_blur: false,
  codec: "libx265",
  bitrate: 2000
};

// Track latest codec adaptation state (updated from edge node frame messages)
let latestCodecState = { gop_size: 120, res_w: 640, res_h: 480 };

// Track latest risk per camera (updated from edge node frame messages)
const cameraRisks = {};  // { camera_id: latest_risk }

// Per-camera Socket.IO preview bytes for the current bandwidth interval
const cameraSioBytes = {};  // { camera_id: bytes }

const BANDWIDTH_MONITOR_INTERVAL_MS = 3000;
const BANDWIDTH_THRESHOLD_KBPS = 128;
let metricsLog = [];

// Names from outside that become part of a path or a command: letters, digits, _ . -
const plainName = v => String(v).replace(/[^A-Za-z0-9_.-]/g, '_').replace(/^\.+/, '_');

// Storage paths. DATA_DIR holds the pictures of /sample and /reconstruct and is
// cleaned up after a week. It used to be called "experiments", the name of the
// repository's research data, which a container setup had mounted there.
const DATA_DIR = path.join(__dirname, 'samples');
const METRICS_CSV = path.join(__dirname, 'metrics_log.csv');
const CONTROL_CSV = path.join(__dirname, 'control_log.csv');
const MOTION_CSV = path.join(__dirname, 'motion_log.csv');

// Ensure paths exist
if (!fs.existsSync(DATA_DIR)) fs.mkdirSync(DATA_DIR, { recursive: true });
if (!fs.existsSync(METRICS_CSV)) fs.writeFileSync(METRICS_CSV, 'timestamp,camera_id,total_clients,total_kbps,sio_kbps,udp_kbps,raw_kbps,bandwidth_saved_pct,bitrate,psnr,ssim,gop_size,res_w,res_h\n');
if (!fs.existsSync(CONTROL_CSV)) fs.writeFileSync(CONTROL_CSV, 'timestamp,experiment_id,control_json\n');
if (!fs.existsSync(MOTION_CSV))  fs.writeFileSync(MOTION_CSV,  'timestamp,camera_id,experiment_id,frame_id,motion_percent,num_rois,rois_json\n');

// Event log
const EVENT_CSV = path.join(__dirname, 'event_log.csv');
const EVENTS_DIR = process.env.CCTV_EVENT_DIR || path.join(__dirname, 'events');
if (!fs.existsSync(EVENT_CSV))  fs.writeFileSync(EVENT_CSV, 'timestamp,camera_id,event_id,risk,state,frame_id,num_rois,hour\n');
if (!fs.existsSync(EVENTS_DIR)) fs.mkdirSync(EVENTS_DIR, { recursive: true });

// In-memory event ring for dashboard queries (last 200)
let eventLog = [];


// -------------------- UDP Monitoring (handled by udpMonitor class above) --------------------
// Each camera gets its own UDP port — listener is created when camera is registered.

// -------------------- Metrics Handling --------------------
function computeRawBitrate(cameraId) {
  // Compute raw uncompressed bitrate from camera resolution + FPS
  // Raw = width × height × 3 bytes/pixel × FPS × 8 bits/byte / 1000 (kbps)
  const cam = cameras.find(c => c.id === cameraId);
  // Use the true capture resolution (orig_w/orig_h) — res_w/res_h is the
  // adaptive stored-stream resolution and must not change the raw input rate.
  let resW = (cam && cam.orig_w) ? cam.orig_w : (cam && cam.res_w) ? cam.res_w : latestCodecState.res_w;
  let resH = (cam && cam.orig_h) ? cam.orig_h : (cam && cam.res_h) ? cam.res_h : latestCodecState.res_h;
  if (!resW || !resH || resW <= 10 || resH <= 10) {
    resW = 640;
    resH = 480;
  }
  const fps = (cam && cam.fps) ? cam.fps : 15;
  const rawKbps = (resW * resH * 3 * fps * 8) / 1000;
  return rawKbps;
}

// Event-archive bytes written per camera in the last 24 h (GB/day).
// Archives are written by the edge node into server/events; scanning is
// cached because the bandwidth monitor runs every 3 s.
const ARCHIVE_SCAN_INTERVAL_MS = 60000;
let archiveScan = { at: 0, byCam: {} };

function getArchiveGBPerDayByCamera() {
  const now = Date.now();
  if (now - archiveScan.at < ARCHIVE_SCAN_INTERVAL_MS) return archiveScan.byCam;
  const cutoff = now - 24 * 3600 * 1000;
  const byCam = {};
  try {
    for (const name of fs.readdirSync(EVENTS_DIR)) {
      const dir = path.join(EVENTS_DIR, name);
      let stat;
      try { stat = fs.statSync(dir); } catch (e) { continue; }
      if (!stat.isDirectory()) continue;
      let camId = null;
      try {
        const ev = JSON.parse(fs.readFileSync(path.join(dir, 'event.json'), 'utf8'));
        camId = ev.camera_id || null;
      } catch (e) { /* not a video archive directory */ }
      if (!camId) {
        const m = name.match(/(camera_[A-Za-z0-9_-]+)$/);
        camId = m ? m[1] : 'unknown';
      }
      let bytes = 0;
      try {
        for (const f of fs.readdirSync(dir)) {
          try {
            const st = fs.statSync(path.join(dir, f));
            if (st.isFile() && st.mtimeMs >= cutoff) bytes += st.size;
          } catch (e) { /* file vanished */ }
        }
      } catch (e) { continue; }
      byCam[camId] = (byCam[camId] || 0) + bytes;
    }
  } catch (e) { /* events dir may not exist yet */ }
  archiveScan = { at: now, byCam };
  return byCam;
}

function addMetricSnapshot(sioKbps, udpKbps, clients, cameraId = "camera_0") {
  const totalKbps = sioKbps + udpKbps;
  const rawKbps = computeRawBitrate(cameraId);
  const cam = cameras.find(c => c.id === cameraId);

  // Use real PSNR/SSIM from cache (populated by /sample). Null means not yet measured.
  const quality = realQualityCache[cameraId] || realQualityCache['camera_0'] || {};
  const psnrVal = quality.psnr !== undefined ? quality.psnr : null;
  const ssimVal = quality.ssim !== undefined ? quality.ssim : null;

  // Net bandwidth saved: incoming preview vs compressed H.265 stream
  // (the definition used by the thesis dashboard, (sio - udp) / sio).
  const bandwidthSavedPct = sioKbps > 0 ? Math.max(0, ((sioKbps - udpKbps) / sioKbps) * 100) : 0;

  // Storage per day: measured compressed stream plus event archives written
  // in the last 24 h. kbps × 1000 / 8 × 86400 / 1e9 = GB/day.
  const storageStreamGB = udpKbps > 0 ? (udpKbps * 1000 / 8 * 86400) / 1e9 : 0;
  const archiveByCam = getArchiveGBPerDayByCamera();
  const archiveBytes = cameraId === 'aggregate'
    ? Object.values(archiveByCam).reduce((a, b) => a + b, 0)
    : (archiveByCam[cameraId] || 0);
  const storageArchiveGB = archiveBytes / 1e9;
  // Recording policy v2 sends its event clips over the same UDP port, so their
  // bytes are in udpKbps already and must not be added a second time.
  const clipsInStream = cameraId === 'aggregate'
    ? cameras.filter(c => c.clips_in_stream).reduce((a, c) => a + (archiveByCam[c.id] || 0), 0)
    : (cam && cam.clips_in_stream ? archiveBytes : 0);
  const storageTotalGB = storageStreamGB + storageArchiveGB - clipsInStream / 1e9;

  const snapshot = {
    timestamp: new Date().toISOString(),
    camera_id: cameraId,
    total_clients: clients,
    total_kbps: Number(totalKbps).toFixed(2),
    sio_kbps: Number(sioKbps).toFixed(2),
    udp_kbps: Number(udpKbps).toFixed(2),
    raw_kbps: Number(rawKbps).toFixed(2),
    bandwidth_saved_pct: Number(bandwidthSavedPct).toFixed(1),
    storage_stream_gb_day: Number(storageStreamGB).toFixed(3),
    storage_archive_gb_day: Number(storageArchiveGB).toFixed(6),
    storage_total_gb_day: Number(storageTotalGB).toFixed(3),
    bitrate: userControl.bitrate,
    psnr: psnrVal,
    ssim: ssimVal,
    quality_measured: psnrVal !== null,
    gop_size: (cam && cam.gop_size) ? cam.gop_size : latestCodecState.gop_size,
    res_w: (cam && cam.res_w) ? cam.res_w : latestCodecState.res_w,
    res_h: (cam && cam.res_h) ? cam.res_h : latestCodecState.res_h,
    fps: (cam && cam.fps) ? cam.fps : 15,
  };

  // Per-camera metrics ring
  if (!cameraMetrics[cameraId]) cameraMetrics[cameraId] = [];
  cameraMetrics[cameraId].push(snapshot);
  if (cameraMetrics[cameraId].length > 300) cameraMetrics[cameraId].shift();

  // Also keep aggregate (legacy) metrics for backward compat
  metricsLog.push(snapshot);
  if (metricsLog.length > 300) metricsLog.shift();

  // Emit to view namespace
  viewNS.emit('metrics', snapshot);

  const row = `${snapshot.timestamp},${cameraId},${snapshot.total_clients},${snapshot.total_kbps},${snapshot.sio_kbps},${snapshot.udp_kbps},${snapshot.raw_kbps},${snapshot.bandwidth_saved_pct},${snapshot.bitrate},${snapshot.psnr},${snapshot.ssim},${snapshot.gop_size},${snapshot.res_w},${snapshot.res_h}\n`;
  fs.appendFile(METRICS_CSV, row, (err) => { if (err) console.error('metrics csv append err', err); });
}

// -------------------- Socket.IO handlers --------------------
streamNS.on('connection', (socket) => {
  console.log('[stream] connected', socket.id);
  totalClients++;

  socket.on('frame', (msg) => {
    try {
      const cameraId = msg.camera_id || "camera_0";
      // 🔹 Bandwidth accounting
      const sizeBytes = Buffer.byteLength(JSON.stringify(msg), 'utf8');
      socketIoBytes += sizeBytes;
      cameraSioBytes[cameraId] = (cameraSioBytes[cameraId] || 0) + sizeBytes;

      // 🔹 Auto-register unknown cameras
      let cam = cameras.find(c => c.id === cameraId);
      if (!cam) {
        cam = { id: cameraId, name: cameraId, source: "socket.io", udp_port: 1234 + cameras.length, status: "online", profile: "balanced", fps: 15, last_seen: new Date().toISOString() };
        cameras.push(cam);
        console.log(`[cameras] Auto-registered: ${cameraId}`);
      } else {
        cam.status = "online";
        cam.last_seen = new Date().toISOString();
      }

      // 🔹 Preview picture to disk, unless the node records by itself
      saveFrame(msg);

      // 🔹 Track codec adaptation state for metrics / CSV logging
      if (msg.gop_size !== undefined) latestCodecState.gop_size = msg.gop_size;
      if (msg.res_w !== undefined) latestCodecState.res_w = msg.res_w;
      if (msg.res_h !== undefined) latestCodecState.res_h = msg.res_h;
      // Store per-camera resolution
      if (cam) {
        if (msg.orig_w !== undefined) cam.orig_w = msg.orig_w;
        if (msg.orig_h !== undefined) cam.orig_h = msg.orig_h;
        if (msg.res_w !== undefined) cam.res_w = msg.res_w;
        if (msg.res_h !== undefined) cam.res_h = msg.res_h;
        if (msg.gop_size !== undefined) cam.gop_size = msg.gop_size;
        if (msg.clips_in_stream !== undefined) cam.clips_in_stream = msg.clips_in_stream;
        cam.fixed_quality = !!msg.fixed_quality;
      }

      // Track risk per camera
      if (msg.risk !== undefined) {
        cameraRisks[cameraId] = msg.risk;
        if (Object.keys(cameraRisks).length <= 5) console.log(`[risk-track] ${cameraId} = ${msg.risk} (total cameras with risk: ${Object.keys(cameraRisks).length})`);
      }

      // 🔹 Live stream to dashboard (with camera_id)
      viewNS.emit('frame', msg);
    } catch (e) {
      console.error('Frame broadcast error:', e);
    }
  });

  socket.on('disconnect', () => {
    totalClients = Math.max(0, totalClients - 1);
    console.log('[stream] disconnected', socket.id);
    cameras.forEach(c => { c.status = "offline"; });
  });
});

viewNS.on('connection', (socket) => {
  console.log('[view] connected', socket.id);

  socket.on('control', (msg) => {
    console.log('[view] control -> streamNS:', msg);
    // Mark that user just sent a control — suppress auto-override for 10s
    lastUserControlTime = Date.now();
    if (msg.privacy_blur !== undefined) userControl.privacy_blur = msg.privacy_blur;
    if (msg.codec !== undefined) userControl.codec = msg.codec;
    if (msg.bitrate !== undefined) userControl.bitrate = msg.bitrate;
    // Forward ALL fields (bg_scale, bg_quality, roi_quality, detect_every_n, etc.) to edge node
    streamNS.emit('control', msg);
    console.log('[view] forwarded to edge:', msg);
  });

  socket.on('auto_adapt_toggle', (msg) => {
    AUTO_ADAPT.enabled = !!msg.enabled;
    console.log(`[auto-adapt] TOGGLE received: enabled=${msg.enabled} → AUTO_ADAPT.enabled=${AUTO_ADAPT.enabled}`);
    // Emit full state using ACTUAL risk (not stale smoothed_risk)
    for (const cam of cameras) {
      const actualRisk = cameraRisks[cam.id];
      if (actualRisk === undefined) continue; // skip cameras with no data
      if (!autoAdaptState[cam.id]) {
        autoAdaptState[cam.id] = { smoothed_risk: actualRisk, last_adjust_time: 0, last_params: null, user_override: {} };
      }
      const state = autoAdaptState[cam.id];
      const matchedRule = AUTO_ADAPT.rules.find(r => actualRisk <= r.max_risk) || AUTO_ADAPT.rules[AUTO_ADAPT.rules.length - 1];
      viewNS.emit('auto_state', {
        camera_id: cam.id,
        enabled: AUTO_ADAPT.enabled,
        smoothed_risk: actualRisk,
        current_rule: matchedRule.label,
        params: { bg_scale: matchedRule.bg_scale, bg_quality: matchedRule.bg_quality, roi_quality: matchedRule.roi_quality, detect_every_n: matchedRule.detect_every_n },
        raw_risk: actualRisk,
      });
    }
  });

  socket.on('disconnect', () => { console.log('[view] disconnected', socket.id); });
});

// -------------------- Bandwidth Monitor (per camera) --------------------
setInterval(() => {
  const interval_s = BANDWIDTH_MONITOR_INTERVAL_MS / 1000;
  const sioKbps  = (socketIoBytes * 8) / interval_s / 1000;

  // Aggregate UDP across all cameras for legacy display
  let totalUdpKbps = 0;
  const udpByCam = {};
  const ports = udpMonitor.getAllPorts();
  for (const port of ports) {
    const camId = udpMonitor.portToCam[port] || "unknown";
    const camUdpBytes = udpMonitor.getBytes(port);
    const camUdpKbps = (camUdpBytes * 8) / interval_s / 1000;
    totalUdpKbps += camUdpKbps;
    if (camId !== "unknown") udpByCam[camId] = (udpByCam[camId] || 0) + camUdpKbps;
    if (camUdpKbps > 0) {
      console.log(`[BW] ${camId} port=${port}: ${camUdpBytes} bytes → ${camUdpKbps.toFixed(1)} kbps`);
    }
    udpMonitor.resetBytes(port);
  }

  // One snapshot per camera that actually carried traffic this interval.
  // Offline cameras must not publish phantom 0-kbps / 100%-saved metrics.
  const camIds = new Set([...Object.keys(cameraSioBytes), ...Object.keys(udpByCam)]);
  for (const camId of camIds) {
    const camSioKbps = ((cameraSioBytes[camId] || 0) * 8) / interval_s / 1000;
    const camUdpKbps = udpByCam[camId] || 0;
    if (camSioKbps <= 0 && camUdpKbps <= 0) continue;
    addMetricSnapshot(camSioKbps, camUdpKbps, totalClients, camId);
  }
  for (const camId of Object.keys(cameraSioBytes)) delete cameraSioBytes[camId];

  const totalKbps = sioKbps + totalUdpKbps;
  console.log(`SIO: ${sioKbps.toFixed(1)} kbps | UDP(total): ${totalUdpKbps.toFixed(1)} kbps | total: ${totalKbps.toFixed(1)} kbps | clients: ${totalClients}`);
  // Aggregate row for /metrics and the bandwidth adaptation logic; it is not
  // a camera, so the dashboard's per-camera filter ignores it.
  addMetricSnapshot(sioKbps, totalUdpKbps, totalClients, "aggregate");

  // Only apply auto-bandwidth adaptation if user hasn't sent a control recently AND auto-adapt is off
  const timeSinceUserControl = Date.now() - lastUserControlTime;
  if (timeSinceUserControl < USER_CONTROL_LOCK_MS || AUTO_ADAPT.enabled) {
    const reason = AUTO_ADAPT.enabled ? 'auto-adapt active' : `user control sent ${Math.round(timeSinceUserControl/1000)}s ago`;
    console.log(`[auto-BW] suppressed — ${reason}`);
    socketIoBytes = 0;
    return;
  }

  // Nodes that send what they store (recording policy v2) have one fixed quality.
  // The detection interval is not touched: it changes the alarm rule, not the rate.
  if (cameras.every(c => c.status !== "online" || c.fixed_quality)) {
    socketIoBytes = 0;
    return;
  }
  let controlMsg = { bg_quality: 30, roi_quality: 90, bg_scale: 0.6, ...userControl };
  if (totalKbps > BANDWIDTH_THRESHOLD_KBPS * 2) {
    controlMsg = { bg_quality: 5, roi_quality: 60, bg_scale: 0.2, ...userControl };
  } else if (totalKbps > BANDWIDTH_THRESHOLD_KBPS) {
    controlMsg = { bg_quality: 10, roi_quality: 80, bg_scale: 0.4, ...userControl };
  }
  streamNS.emit('control', controlMsg);

  socketIoBytes = 0;
}, BANDWIDTH_MONITOR_INTERVAL_MS);

// -------------------- Auto-Adapt Engine (Risk-Based) --------------------
const AUTO_ADAPT = {
  enabled: false,
  interval_ms: 3000,
  cooldown_ms: 5000,
  change_threshold: 0.05,
  user_lock_ms: 15000,
  // Risk → parameter mapping
  rules: [
    { max_risk: 0.25, bg_scale: 0.3, bg_quality: 10, roi_quality: 60, detect_every_n: 6, label: "normal" },
    { max_risk: 0.55, bg_scale: 0.6, bg_quality: 30, roi_quality: 85, detect_every_n: 3, label: "alert" },
    { max_risk: 1.00, bg_scale: 1.0, bg_quality: 55, roi_quality: 95, detect_every_n: 1, label: "critical" },
  ],
};

// Per-camera auto-adapt state
const autoAdaptState = {};  // { camera_id: { smoothed_risk, last_adjust_time, last_params, user_override } }

function getAutoAdaptParams(cameraId, risk) {
  const now = Date.now();
  if (!autoAdaptState[cameraId]) {
    autoAdaptState[cameraId] = { smoothed_risk: 0, last_adjust_time: 0, last_params: null, user_override: {} };
  }
  const state = autoAdaptState[cameraId];

  // EMA smoothing on server-side risk
  state.smoothed_risk = 0.3 * risk + 0.7 * state.smoothed_risk;

  // Check cooldown (skip only if NOT first run)
  if (state.last_params !== null && (now - state.last_adjust_time) < AUTO_ADAPT.cooldown_ms) {
    return null; // too soon, but only after first successful apply
  }

  // Find matching rule
  const matchedRule = AUTO_ADAPT.rules.find(r => state.smoothed_risk <= r.max_risk) || AUTO_ADAPT.rules[AUTO_ADAPT.rules.length - 1];

  state.last_adjust_time = now;
  state.last_params = { bg_scale: matchedRule.bg_scale, bg_quality: matchedRule.bg_quality, roi_quality: matchedRule.roi_quality };
  return {
    bg_scale: matchedRule.bg_scale,
    bg_quality: matchedRule.bg_quality,
    roi_quality: matchedRule.roi_quality,
    detect_every_n: matchedRule.detect_every_n,
    _auto_label: matchedRule.label,
    _smoothed_risk: state.smoothed_risk,
  };
}

// Auto-adapt loop
setInterval(() => {
  if (!AUTO_ADAPT.enabled) {
    return;
  }
  console.log(`[auto-adapt] loop running, cameras=${cameras.map(c=>c.id).join(',')} risk_keys=${Object.keys(cameraRisks).join(',')}`);

  // Get latest risk per camera from frame tracking
  for (const cam of cameras) {
    const risk = cameraRisks[cam.id];

    // Skip cameras with no risk data — don't emit "waiting" for inactive cameras
    if (risk === undefined) continue;

    // Ensure state exists
    if (!autoAdaptState[cam.id]) {
      autoAdaptState[cam.id] = { smoothed_risk: 0, last_adjust_time: 0, last_params: null, user_override: {} };
    }
    const state = autoAdaptState[cam.id];

    const params = getAutoAdaptParams(cam.id, risk);
    if (params) {
      const msg = { camera_id: cam.id, ...params };
      delete msg._auto_label;
      delete msg._smoothed_risk;
      streamNS.emit('control', msg);
      console.log(`[auto-adapt] ${cam.id} risk=${risk.toFixed(3)} smoothed=${state.smoothed_risk.toFixed(3)} → ${params._auto_label} bg_s=${params.bg_scale} bg_q=${params.bg_quality} roi_q=${params.roi_quality}`);
    }

    // Always emit auto state to dashboard
    const matchedRule = AUTO_ADAPT.rules.find(r => state.smoothed_risk <= r.max_risk) || AUTO_ADAPT.rules[0];
    viewNS.emit('auto_state', {
      camera_id: cam.id,
      enabled: AUTO_ADAPT.enabled,
      smoothed_risk: state.smoothed_risk,
      current_rule: matchedRule.label,
      params: state.last_params || { bg_scale: matchedRule.bg_scale, bg_quality: matchedRule.bg_quality, roi_quality: matchedRule.roi_quality, detect_every_n: matchedRule.detect_every_n },
      raw_risk: risk,
    });
  }
}, AUTO_ADAPT.interval_ms);

// ===================== CAMERA REGISTRY API =====================

// GET /cameras — list all registered cameras
app.get('/cameras', (req, res) => {
  res.json(cameras.map(c => ({
    id: c.id,
    name: c.name,
    source: c.source,
    udp_port: c.udp_port,
    status: c.status,
    profile: c.profile,
    last_seen: c.last_seen,
  })));
});

// POST /cameras — register a new camera (or update existing)
app.post('/cameras', (req, res) => {
  try {
    const { id, name, source, profile, udp_port, fps } = req.body;
    if (!id || !source) {
      return res.status(400).json({ error: "id and source are required" });
    }

    const existing = cameras.findIndex(c => c.id === id);
    const port = udp_port || 1234 + cameras.length;
    const camDef = {
      id,
      name: name || id,
      source,
      udp_port: port,
      status: "registered",
      profile: profile || "balanced",
      fps: fps || 15,
      last_seen: null,
    };

    if (existing >= 0) {
      cameras[existing] = { ...cameras[existing], ...camDef };
    } else {
      cameras.push(camDef);
    }

    // Start UDP listener for this camera
    udpMonitor.addListener(port, id);

    console.log(`[cameras] Registered ${id} on UDP port ${port}`);
    res.json({ success: true, camera: camDef });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// DELETE /cameras/:id — remove a camera
app.delete('/cameras/:id', (req, res) => {
  const id = req.params.id;
  const idx = cameras.findIndex(c => c.id === id);
  if (idx < 0) return res.status(404).json({ error: "Camera not found" });

  const cam = cameras[idx];
  udpMonitor.removeListener(cam.udp_port);
  cameras.splice(idx, 1);
  console.log(`[cameras] Removed ${id}`);
  res.json({ success: true, removed: id });
});

// PUT /cameras/:id — update a camera
app.put('/cameras/:id', (req, res) => {
  try {
    const id = req.params.id;
    const idx = cameras.findIndex(c => c.id === id);
    if (idx < 0) return res.status(404).json({ error: "Camera not found" });

    const { name, source, udp_port, fps, enabled } = req.body;
    if (name) cameras[idx].name = name;
    if (source) cameras[idx].source = source;
    if (udp_port) cameras[idx].udp_port = udp_port;
    if (fps) cameras[idx].fps = fps;
    if (enabled !== undefined) cameras[idx].enabled = enabled;

    console.log(`[cameras] Updated ${id}`);
    res.json({ success: true, camera: cameras[idx] });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// POST /cameras/save — save current cameras to YAML file
app.post('/cameras/save', (req, res) => {
  try {
    const fs = require('fs');
    const yaml = require('js-yaml');
    const configPath = path.join(__dirname, '..', 'configs', 'cameras.yaml');

    const camData = cameras.map(c => ({
      id: c.id,
      name: c.name,
      source: c.source,
      udp_port: c.udp_port,
      fps: c.fps || 15,
      enabled: c.enabled !== false,
    }));

    const yamlStr = yaml.dump({ cameras: camData }, { lineWidth: 120 });
    fs.writeFileSync(configPath, yamlStr, 'utf8');
    console.log(`[cameras] Saved ${cameras.length} cameras to ${configPath}`);
    res.json({ success: true, saved: cameras.length, path: configPath });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// GET /cameras/:id/metrics — per-camera metrics history
app.get('/cameras/:id/metrics', (req, res) => {
  const id = req.params.id;
  res.json(cameraMetrics[id] || []);
});

// ===================== ACTIVITY HEATMAP (UPGRADED) =====================

// Per-camera heatmap: sparse grid of detection positions
// resolution: normalized 0.0-1.0 coordinates, decay over time
const heatmaps = {}; // camera_id -> [{x, y, ttl, createdAt, weight, spread}]
const HEATMAP_DECAY_SECONDS = 300; // 5 minutes
const HEATMAP_MAX_POINTS = 10000; // increased capacity for smoother heatmaps

// Gaussian kernel for spatial smoothing at POST time
function gaussianWeight(dx, dy, sigma) {
  return Math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
}

// Convert grid cell weight into spread sub-points for smooth rendering
function spreadPoint(cx, cy, weight, gridRes) {
  const points = [];
  const sigma = 0.8; // spread radius in grid cells
  const radius = Math.ceil(sigma * 2.5);
  const cellW = gridRes.w;
  const cellH = gridRes.h;

  for (let gy = -radius; gy <= radius; gy++) {
    for (let gx = -radius; gx <= radius; gx++) {
      const nx = cx + gx * cellW;
      const ny = cy + gy * cellH;
      if (nx < 0 || nx > 1 || ny < 0 || ny > 1) continue;
      const w = gaussianWeight(gx, gy, sigma);
      if (w < 0.01) continue;
      points.push({ x: nx, y: ny, w: weight * w });
    }
  }
  return points;
}

// POST /heatmap — receive ROI positions for heatmap accumulation
app.post('/heatmap', (req, res) => {
  try {
    const { camera_id, rois, orig_w, orig_h } = req.body;
    if (!camera_id || !rois) return res.json({ success: false });

    if (!heatmaps[camera_id]) heatmaps[camera_id] = [];
    const now = Date.now();

    for (const roi of rois) {
      const bbox = roi.bbox;
      if (!bbox || !Array.isArray(bbox) || bbox.length < 4) continue;

      const [x1, y1, x2, y2] = bbox;
      const imgW = orig_w || 640;
      const imgH = orig_h || 480;
      if (imgW <= 0 || imgH <= 0) continue;

      const cx = ((x1 + x2) / 2) / imgW;
      const cy = ((y1 + y2) / 2) / imgH;
      // Validate coordinates
      if (typeof cx !== 'number' || typeof cy !== 'number' ||
          !isFinite(cx) || !isFinite(cy) ||
          cx < 0 || cx > 1 || cy < 0 || cy > 1) continue;

      const baseWeight = roi.priority === "high" ? 3.0 : roi.priority === "medium" ? 2.0 : 1.0;

      // Apply Gaussian spatial spread at ingest time for smoother distribution
      const gridRes = { w: 1.0 / Math.min(imgW, 640), h: 1.0 / Math.min(imgH, 480) };
      const spreadPoints = spreadPoint(cx, cy, baseWeight, gridRes);
      for (const sp of spreadPoints) {
        heatmaps[camera_id].push({
          x: sp.x,
          y: sp.y,
          ttl: now + HEATMAP_DECAY_SECONDS * 1000,
          createdAt: now,
          weight: sp.w,
        });
      }
    }

    // Trim expired entries and keep within capacity
    heatmaps[camera_id] = heatmaps[camera_id].filter(h => h.ttl > now);
    if (heatmaps[camera_id].length > HEATMAP_MAX_POINTS) {
      // Remove oldest points first (stale regions)
      heatmaps[camera_id].sort((a, b) => a.createdAt - b.createdAt);
      heatmaps[camera_id] = heatmaps[camera_id].slice(-HEATMAP_MAX_POINTS);
    }

    res.json({ success: true, points: heatmaps[camera_id].length });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// GET /heatmap/:cameraId — get heatmap data as normalized points with time-decay weight
app.get('/heatmap/:cameraId', (req, res) => {
  const cameraId = req.params.cameraId;
  const now = Date.now();
  if (heatmaps[cameraId]) {
    heatmaps[cameraId] = heatmaps[cameraId].filter(h => h.ttl > now);
    // Apply time-decay: points age from full weight to 0 as they approach TTL
    const ageDecayed = heatmaps[cameraId].map(h => {
      const age = (now - h.createdAt) / 1000; // age in seconds
      const decayFactor = Math.max(0, 1 - (age / HEATMAP_DECAY_SECONDS));
      return {
        x: h.x,
        y: h.y,
        weight: h.weight * decayFactor,
      };
    });
    res.json(ageDecayed);
  } else {
    res.json([]);
  }
});

// ===================== UNIFIED RECORDING API =====================

const playback = require("./playback")(RECORDINGS_DIR, EVENTS_DIR);

// GET /recordings — list available recording dates per camera
app.get('/recordings', (req, res) => {
  res.json(playback.cameras());
});

// GET /recordings/:cameraId/:date — list pictures for a camera+date, in the order of time
app.get('/recordings/:cameraId/:date', (req, res) => {
  res.json(playback.list(req.params.cameraId, req.params.date));
});

// GET /recordings/:cameraId/:date/frame/:frameName — serve a specific picture
app.get('/recordings/:cameraId/:date/frame/:frameName', async (req, res) => {
  try {
    const file = await playback.picture(req.params.cameraId, req.params.date, req.params.frameName);
    if (!file) return res.status(404).send('Frame not found');
    res.sendFile(file);
  } catch (err) {
    console.error('[playback]', err.message);
    res.status(500).json({ error: 'the picture could not be decoded' });
  }
});

// ===================== HTTP Endpoints =====================
app.get('/config/:profile', (req, res) => {
  const profile = plainName(req.params.profile);
  const configPath = path.join(__dirname, '..', 'configs', `${profile}.yaml`);
  if (fs.existsSync(configPath)) {
      try {
          const fileContents = fs.readFileSync(configPath, 'utf8');
          const data = yaml.load(fileContents);
          res.json(data);
      } catch (e) {
          res.status(500).json({ error: e.message });
      }
  } else {
      res.status(404).json({ error: "Config not found" });
  }
});

// POST /control
app.post('/control', (req, res) => {
  const ctrl = req.body || {};
  const experimentId = ctrl.experiment_id || '';
  console.log('[HTTP] /control received:', ctrl);

  const ts = new Date().toISOString();
  const row = `${ts},${experimentId},"${JSON.stringify(ctrl).replace(/"/g, '""')}"\n`;
  fs.appendFile(CONTROL_CSV, row, (err) => { if (err) console.error('control csv append err', err); });

  streamNS.emit('control', ctrl);
  res.json({ success: true, applied: ctrl });
});

// GET /metrics (history)
app.get('/metrics', (req, res) => { res.json(metricsLog); });

// GET /metrics/live
app.get('/metrics/live', (req, res) => {
  if (metricsLog.length === 0) return res.json({ message: 'No metrics yet' });
  res.json(metricsLog[metricsLog.length-1]);
});

// POST /sample — receive base64 orig/recon images + rois + meta
// Also computes REAL PSNR/SSIM and caches them for live metrics
app.post('/sample', async (req, res) => {
  try {
    const payload = req.body || {};
    const experimentId = plainName(payload.experiment_id || `exp_${Date.now()}`);
    const cameraId    = payload.camera_id || 'camera_0';
    const expDir = path.join(DATA_DIR, experimentId);
    if (!fs.existsSync(expDir)) fs.mkdirSync(expDir, { recursive: true });

    // === Save images and metadata ===
    const metaPath = path.join(expDir, 'meta.json');
    const metaToSave = {
      received_at: new Date().toISOString(),
      frame_id: payload.frame_id || null,
      timestamp: payload.timestamp || Date.now() / 1000,
      rois: payload.rois || [],
      meta: payload.meta || {},
      experiment_id: experimentId
    };
    fs.writeFileSync(metaPath, JSON.stringify(metaToSave, null, 2));

    if (payload.orig_b64) {
      const origPath = path.join(expDir, 'orig.jpg');
      fs.writeFileSync(origPath, Buffer.from(payload.orig_b64, 'base64'));
    }
    if (payload.recon_b64) {
      const reconPath = path.join(expDir, 'recon.jpg');
      fs.writeFileSync(reconPath, Buffer.from(payload.recon_b64, 'base64'));
    }
    if (payload.rois) {
      const roisPath = path.join(expDir, 'rois.json');
      fs.writeFileSync(roisPath, JSON.stringify(payload.rois, null, 2));
    }

    console.log(`[sample] saved for experiment ${experimentId}`);

    // === Compute REAL PSNR/SSIM asynchronously ===
    if (payload.orig_b64 && payload.recon_b64) {
      computeQualityMetrics(payload.orig_b64, payload.recon_b64)
        .then(({ psnr, ssim }) => {
          if (psnr !== null) {
            realQualityCache[cameraId] = { psnr, ssim, timestamp: Date.now(), experiment_id: experimentId };
            console.log(`[quality] ${cameraId}: PSNR=${psnr} dB  SSIM=${ssim}`);
            // Broadcast updated quality to dashboard
            viewNS.emit('quality_update', { camera_id: cameraId, psnr, ssim, experiment_id: experimentId });
          }
          // Save metrics sidecar next to the images
          const qPath = path.join(expDir, 'quality_metrics.json');
          fs.writeFileSync(qPath, JSON.stringify({ psnr, ssim, computed_at: new Date().toISOString() }, null, 2));
        })
        .catch(e => console.error('[quality] async error:', e.message));
    }

    // === Resolve pending sample request ===
    if (pendingSampleRequest && pendingSampleRequest.experimentId === experimentId) {
      pendingSampleRequest.respond();
      pendingSampleRequest = null;
    }

    res.json({ success: true, experiment_id: experimentId, saved: true });

  } catch (err) {
    console.error('Error /sample:', err);
    res.status(500).json({ success: false, error: err.message });
  }
});

// GET /quality — return latest real PSNR/SSIM per camera
app.get('/quality', (req, res) => {
  res.json(realQualityCache);
});

// GET /quality/:cameraId
app.get('/quality/:cameraId', (req, res) => {
  const cid = req.params.cameraId;
  res.json(realQualityCache[cid] || { psnr: null, ssim: null, quality_measured: false });
});


// POST /motion - new endpoint for motion reports (from edge node)
app.post('/motion', (req, res) => {
  try {
    const p = req.body || {};
    const cameraId = p.camera_id || "camera_0";
    const experimentId = p.experiment_id || '';
    const frameId = p.frame_id || '';
    const motionPercent = Number(p.motion_percent || 0);
    const rois = p.rois || [];
    const numRois = rois.length;

    // append to motion CSV (single file, no per-experiment dirs)
    const ts = new Date().toISOString();
    const row = `${ts},${cameraId},${experimentId},${frameId},${motionPercent},${numRois},"${JSON.stringify(rois).replace(/"/g,'""')}"\n`;
    fs.appendFile(MOTION_CSV, row, (err) => { if (err) console.error('motion csv append err', err); });

    viewNS.emit('motion', { timestamp: ts, motion_percent: motionPercent, num_rois: numRois });

    res.json({ success: true, experiment_id: experimentId, motion_percent: motionPercent, num_rois: numRois });
  } catch (err) {
    console.error('Error /motion:', err);
    res.status(500).json({ success: false, error: err.message });
  }
});

// POST /event — receive risk-state change from edge node
app.post('/event', (req, res) => {
  try {
    const p = req.body || {};
    const cameraId = p.camera_id || "camera_0";
    const eventId   = plainName(p.event_id || `evt_${Date.now()}`);
    // coalesced evidence (event_archive video-v2): the archive holding this onset
    const archiveId = p.archive_id ? plainName(p.archive_id) : null;
    const risk      = Number(p.risk      || 0);
    const state     = p.state     || 'unknown';
    const frameId   = p.frame_id  || '';
    const numRois   = Number(p.num_rois  || 0);
    const hour      = Number(p.hour      ?? -1);
    const rois      = p.rois      || [];

    // Nodes try again until an event has arrived (edge-node/server_link.py): it can
    // come late, hence its own time, and twice when only the answer got lost
    if (eventLog.some(e => e.eventId === eventId)) return res.json({ success: true, event_id: eventId });
    const ts = new Date(p.t ? p.t * 1000 : Date.now()).toISOString();

    // Append to CSV
    const row = `${ts},${cameraId},${eventId},${risk},${state},${frameId},${numRois},${hour}\n`;
    fs.appendFile(EVENT_CSV, row, err => { if (err) console.error('event csv err', err); });

    // Save full event JSON (with ROIs) to events/<event_id>.json
    const evPath = path.join(EVENTS_DIR, `${eventId}.json`);
    fs.writeFileSync(evPath, JSON.stringify({ ts, cameraId, eventId, archiveId, risk, state, frameId, numRois, hour, rois }, null, 2));

    // Push to in-memory ring
    const entry = { ts, cameraId, eventId, archiveId, risk, state, frameId, numRois, hour };
    eventLog.push(entry);
    if (eventLog.length > 200) eventLog.shift();

    // Broadcast to all dashboard clients
    viewNS.emit('event', entry);

    console.log(`[event] ${state.toUpperCase()} | risk=${risk} | ${eventId}`);
    res.json({ success: true, event_id: eventId });
  } catch (err) {
    console.error('Error /event:', err);
    res.status(500).json({ success: false, error: err.message });
  }
});

// GET /events — return recent event log
app.get('/events', (req, res) => {
  res.json(eventLog);
});

// POST /ptz_trigger {camera_id, spatial_x, spatial_y}: turn a camera toward a place in
// its picture (0..1 from the left and from the top). Forwarded to the edge node(s)
app.post('/ptz_trigger', (req, res) => {
  try {
    const p = req.body || {};
    console.log(`[PTZ] ${p.camera_id || 'all cameras'}: x=${p.spatial_x} y=${p.spatial_y}`);
    streamNS.emit('ptz_audio_trigger', p);
    res.json({ success: true });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// RECONSTRUCT endpoint (FFmpeg capture + PSNR) - existing from previous upgrade
function runFFmpeg(cmd) {
  return new Promise((resolve, reject) => {
    exec(cmd, { maxBuffer: 1024 * 500 }, (err, stdout, stderr) => {
      if (err) reject(stderr || err.message);
      else resolve(stdout);
    });
  });
}
app.post("/reconstruct", async (req, res) => {
  const experimentId = plainName(req.body.experiment_id || `auto_${Date.now()}`);
  const outDir = path.join(DATA_DIR, experimentId);
  if (!fs.existsSync(outDir)) fs.mkdirSync(outDir, { recursive: true });

  const origPath = path.join(outDir, "orig_ffmpeg.jpg");
  const compPath = path.join(outDir, "comp_ffmpeg.jpg");

  try {
    console.log("[RECON] Capturing original reference frame from RTSP...");
    await runFFmpeg(`ffmpeg -y -ss 2 -i rtsp://localhost:8554/live -vframes 1 ${origPath} -loglevel error`);
    console.log("[RECON] Capturing compressed stream frame (UDP)...");
    await runFFmpeg(`ffmpeg -y -ss 2 -i udp://localhost:1234 -vframes 1 ${compPath} -loglevel error`);

    const sharp = require("sharp");
    const img1 = await sharp(origPath).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    const img2 = await sharp(compPath).ensureAlpha().raw().toBuffer({ resolveWithObject: true });

    function computeMSE(a, b) {
      let s = 0;
      for (let i = 0; i < a.length; i++) {
        const d = a[i] - b[i];
        s += d * d;
      }
      return s / a.length;
    }

    const mse = computeMSE(img1.data, img2.data);
    const psnr = 10 * Math.log10((255 * 255) / mse);

    console.log(`[RECON] PSNR = ${psnr.toFixed(2)} dB`);
    const result = { experiment_id: experimentId, psnr: Number(psnr.toFixed(2)), orig_file: "orig_ffmpeg.jpg", comp_file: "comp_ffmpeg.jpg" };
    fs.writeFileSync(path.join(outDir, "result.json"), JSON.stringify(result, null, 2));
    res.json({ success: true, result });
  } catch (err) {
    console.error('[RECON ERROR]', err);
    res.status(500).json({ error: String(err) });
  }
});

// Health route
app.get('/', (req, res) => {
  res.send('CCTV Compression Server Running. Use /metrics, /control, /sample, /motion, /reconstruct.');
});

// -------------------- REQUEST SAMPLE ENDPOINT (Upgrade 3) --------------------
// evaluate.py uses this to request the next pair of orig/recon frames.

let pendingSampleRequest = null;

app.post('/request_sample', (req, res) => {
  try {
    const experimentId = plainName(req.body.experiment_id || `exp_${Date.now()}`);
    console.log(`[HTTP] /request_sample received for experiment: ${experimentId}`);

    // Store resolver to trigger when /sample arrives
    pendingSampleRequest = {
      experimentId,
      timestamp: Date.now(),
      respond: () => {
        console.log(`[HTTP] Resolving pending sample request for ${experimentId}`);
        res.json({ success: true, experiment_id: experimentId });
      }
    };

    // Auto-expire after 15 seconds
    setTimeout(() => {
      if (pendingSampleRequest && pendingSampleRequest.experimentId === experimentId) {
        console.log(`[HTTP] sample request timeout for ${experimentId}`);
        pendingSampleRequest = null;
        res.status(504).json({ success: false, error: "timeout waiting for sample" });
      }
    }, 15000);

  } catch (err) {
    console.error('Error /request_sample:', err);
    res.status(500).json({ success: false, error: err.message });
  }
});

// ===================== PLAYBACK API =====================

// GET list of recorded frames
app.get("/playback/list", (req, res) => {
  try {
    if (!req.query.date) return res.status(400).json({ error: "date required" });
    const date = plainName(req.query.date);

    const baseDir = path.join(RECORDINGS_DIR, date, "bg");
    if (!fs.existsSync(baseDir)) return res.json([]);

    const frames = fs.readdirSync(baseDir)
      .filter(f => f.endsWith(".jpg"))
      .sort();

    res.json(frames);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});


// POST reconstruct a single frame
app.post("/playback/frame", async (req, res) => {
  try {
    if (!req.body.date || !req.body.frame) {
      return res.status(400).json({ error: "date and frame required" });
    }
    const date = plainName(req.body.date), frame = plainName(req.body.frame);

    const bgPath = path.join(RECORDINGS_DIR, date, "bg", frame);
    const roiDir = path.join(RECORDINGS_DIR, date, "roi");
    const metaPath = path.join(
      RECORDINGS_DIR,
      date,
      "meta",
      frame.replace(".jpg", ".json")
    );

    if (!fs.existsSync(bgPath) || !fs.existsSync(metaPath)) {
      return res.status(404).json({ error: "frame not found" });
    }

    const sharp = require("sharp");

    let base = sharp(bgPath);
    const meta = JSON.parse(fs.readFileSync(metaPath));

    // overlay ROI crops
    for (let i = 0; i < meta.rois.length; i++) {
      const roi = meta.rois[i];
      const roiImgPath = path.join(
        roiDir,
        frame.replace(".jpg", `_roi${i}.jpg`)
      );

      if (!fs.existsSync(roiImgPath)) continue;

      base = base.composite([
        {
          input: roiImgPath,
          left: roi.bbox[0],
          top: roi.bbox[1],
        },
      ]);
    }

    const output = await base.jpeg().toBuffer();

    res.json({
      vis_frame: output.toString("base64"),
      frame,
    });

  } catch (err) {
    console.error("Playback error:", err);
    res.status(500).json({ error: err.message });
  }
});

app.get("/playback/:date", (req, res) => {
  try {
    const date = plainName(req.params.date);
    const base = path.join(RECORDINGS_DIR, date);
    const metaPath = path.join(base, "meta.json");

    if (!fs.existsSync(metaPath)) {
      return res.status(404).json({ error: "No recordings for date" });
    }

    const meta = JSON.parse(fs.readFileSync(metaPath));
    res.json(meta);
  } catch (e) {
    res.status(500).json({ error: e.message });
  }
});

app.get("/frame/:date/:id", (req, res) => {
  try {
    const id = req.params.id, date = plainName(req.params.date);
    const base = path.join(RECORDINGS_DIR, date);
    const meta = JSON.parse(fs.readFileSync(path.join(base, "meta.json")));

    const entry = meta.find(f => f.frame_id == id);
    if (!entry) return res.status(404).send("Frame not found");

    const py = spawn("python3", [
      "reconstruct.py",
      base,
      JSON.stringify(entry)
    ]);

    let buf = [];
    py.stdout.on("data", d => buf.push(d));
    py.on("close", () => {
      res.type("image/jpeg").send(Buffer.concat(buf));
    });
  } catch (e) {
    res.status(500).send(e.message);
  }
});


// ===================== RETENTION & HOUSEKEEPING =====================

const RETENTION_INTERVAL_MS = 3600000; // 1 hour
const RETENTION_DAYS = Number(process.env.RETENTION_DAYS || 7);               // previews, CSVs
const EVENT_RETENTION_DAYS = Number(process.env.EVENT_RETENTION_DAYS || 30);   // event clips: evidence

function rotateCsv(filePath, header) {
  if (!fs.existsSync(filePath)) return;
  const lines = fs.readFileSync(filePath, 'utf8').split('\n').filter(Boolean);
  if (lines.length <= 1) return; // header only or empty

  const now = Date.now();
  const cutoff = now - 7 * 86400 * 1000;
  const kept = [lines[0]]; // keep header

  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    const ts = line.split(',')[0];
    const lineTime = new Date(ts).getTime();
    if (!isNaN(lineTime) && lineTime >= cutoff) {
      kept.push(line);
    }
  }

  if (kept.length < lines.length) {
    fs.writeFileSync(filePath, kept.join('\n') + '\n');
    console.log(`[retention] Rotated ${path.basename(filePath)}: ${lines.length} -> ${kept.length} rows`);
  }
}

function runHousekeeping() {
  // Purge old preview pictures
  try { purgeOldRecordings(); } catch (e) { console.error('[retention] Recording purge error:', e.message); }

  // Purge old event directories
  try {
    if (fs.existsSync(EVENTS_DIR)) {
      const now = Date.now();
      const cutoff = now - EVENT_RETENTION_DAYS * 86400 * 1000;
      const entries = fs.readdirSync(EVENTS_DIR);
      for (const entry of entries) {
        const entryPath = path.join(EVENTS_DIR, entry);
        const stat = fs.statSync(entryPath);
        if (stat.isDirectory() && stat.mtimeMs < cutoff) {
          fs.rmSync(entryPath, { recursive: true, force: true });
          console.log(`[retention] Purged old event: ${entry}`);
        }
      }
    }
  } catch (e) { console.error('[retention] Event purge error:', e.message); }

  // Rotate CSVs (keep 7 days)
  rotateCsv(METRICS_CSV, 'timestamp,camera_id,total_clients,total_kbps,sio_kbps,udp_kbps,raw_kbps,bandwidth_saved_pct,bitrate,psnr,ssim,gop_size,res_w,res_h');
  rotateCsv(MOTION_CSV, 'timestamp,camera_id,experiment_id,frame_id,motion_percent,num_rois,rois_json');
  rotateCsv(EVENT_CSV, 'timestamp,camera_id,event_id,risk,state,frame_id,num_rois,hour');

  // Clean up old samples (7 days)
  try {
    if (fs.existsSync(DATA_DIR)) {
      const now = Date.now();
      const cutoff = now - 7 * 86400 * 1000;
      const dirs = fs.readdirSync(DATA_DIR);
      for (const d of dirs) {
        const dp = path.join(DATA_DIR, d);
        if (dp.includes('.')) continue; // skip files
        try {
          const stat = fs.statSync(dp);
          if (stat.isDirectory() && stat.mtimeMs < cutoff) {
            fs.rmSync(dp, { recursive: true, force: true });
          }
        } catch (e) { /* race condition, skip */ }
      }
    }
  } catch (e) { console.error('[retention] Sample purge error:', e.message); }
}

// stop.sh, Ctrl+C: leave through exit(), so that playback removes its pictures
for (const sig of ['SIGTERM', 'SIGINT']) process.on(sig, () => process.exit(0));

// Run on startup + every hour
runHousekeeping();
setInterval(runHousekeeping, RETENTION_INTERVAL_MS);

console.log(`[retention] Housekeeping every ${RETENTION_INTERVAL_MS/60000} minutes (previews ${RETENTION_DAYS} days, event clips ${EVENT_RETENTION_DAYS} days)`);

// Start server
const PORT = process.env.PORT || 5000;
server.listen(PORT, () => console.log(`Server running on port ${PORT}`));