"use strict";

const TRAIL_POINTS = 2000;
const REMOVE_AFTER_STALE_MS = 30_000;

const tracks = new Map(); // uid -> {marker, item, name, info, trail, staleAt, data}
const statusLine = document.getElementById("status");
const list = document.getElementById("tracks");
const follow = document.getElementById("follow");

const map = L.map("map", { zoomControl: true }).setView([37.721, -122.4723], 18);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  keepBuffer: 6, // The view moves with the vehicle, so keep more of the surroundings loaded.
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
}).addTo(map);
map.attributionControl.setPosition("bottomleft"); // The camera view covers the right corner.
map.on("dragstart", () => { follow.checked = false; });

// CoT types are "a-<affiliation>-...". The bridge itself is a friend.
const isFriend = (type) => type.startsWith("a-f");

// Remarks and callsigns may come from outside, so they only ever reach the page as text nodes.
function element(tag, className, text = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function icon(track) {
  const color = isFriend(track.type) ? "var(--friend)" : "var(--unknown)";
  const arrow = track.course === null ? "" :
    `<path d="M0 -17 L5 -9 L-5 -9 Z" fill="${color}" stroke="#fff" transform="rotate(${Number(track.course)})"/>`;
  return L.divIcon({
    className: "marker",
    iconSize: [20, 20],
    html: `<svg width="20" height="20" viewBox="-10 -10 20 20">${arrow}` +
      `<circle r="7" fill="${color}" stroke="#fff" stroke-width="2"/></svg>`,
  });
}

function describe(track) {
  const parts = [`${track.lat.toFixed(5)}, ${track.lon.toFixed(5)}`];
  if (track.speed !== null) parts.push(`${track.speed.toFixed(1)} m/s`);
  if (track.course !== null) parts.push(`${Math.round(track.course)}°`);
  if (track.ce !== null) parts.push(`±${track.ce.toFixed(0)} m`);
  if (track.remarks) parts.push(track.remarks);
  return parts.join(" · ");
}

function create(track) {
  const item = element("li", "");
  const name = element("div", "name");
  const info = element("div", "info");
  item.append(name, info);
  list.append(item);
  const friend = isFriend(track.type);
  item.style.setProperty("--color", friend ? "var(--friend)" : "var(--unknown)");
  const label = element("span", "");
  const marker = L.marker([track.lat, track.lon], { icon: icon(track), zIndexOffset: friend ? 1000 : 0 })
    // Detections crowd together, so their names appear on hover. The list always shows them.
    .bindTooltip(label, { permanent: friend, direction: "right", offset: [12, 0] })
    .addTo(map);
  const trail = friend ? L.polyline([], { color: "#1f7fd1", weight: 3, opacity: .6 }).addTo(map) : null;
  return { item, name, info, label, marker, trail };
}

function update(track) {
  let entry = tracks.get(track.uid);
  if (!entry) tracks.set(track.uid, entry = create(track));
  const position = [track.lat, track.lon];
  entry.staleAt = performance.now() + track.stale_in * 1000;
  entry.name.textContent = entry.label.textContent = track.callsign;
  entry.info.textContent = describe(track);
  entry.marker.setLatLng(position).setIcon(icon(track));
  if (entry.trail) {
    // The simulated route jumps back to its start. Do not draw a line across the map for that.
    const last = entry.trail.getLatLngs().at(-1);
    if (last && map.distance(last, position) > 200) entry.trail.setLatLngs([]);
    entry.trail.addLatLng(position);
    const points = entry.trail.getLatLngs();
    if (points.length > TRAIL_POINTS) entry.trail.setLatLngs(points.slice(-TRAIL_POINTS));
    if (follow.checked) map.panTo(position, { animate: false });
  }
  markStale(entry);
}

function remove(uid) {
  const entry = tracks.get(uid);
  if (!entry) return;
  entry.marker.remove();
  entry.trail?.remove();
  entry.item.remove();
  tracks.delete(uid);
}

function markStale(entry) {
  const stale = performance.now() > entry.staleAt;
  entry.item.classList.toggle("stale", stale);
  entry.marker.getElement()?.classList.toggle("stale", stale);
}

setInterval(() => {
  for (const [uid, entry] of tracks) {
    if (performance.now() > entry.staleAt + REMOVE_AFTER_STALE_MS) remove(uid);
    else markStale(entry);
  }
}, 1000);

// ---- Choice of drive ----
const driveRow = document.getElementById("drive-row");
const driveSelect = document.getElementById("drive");
let liveSocket = null;
let drive = null; // The one that is playing.
let wantedDrive = null; // Asked for, but not playing yet.
let wantedUntil = 0;

function showDrives(drives) {
  driveRow.hidden = !drives?.current;
  if (driveRow.hidden) return;
  const options = drives.choices.map(({ name, description, ready }) => {
    const option = element("option", "", ready ? description : `${description} (not downloaded yet)`);
    option.value = name;
    option.disabled = !ready;
    return option;
  });
  // Replacing the options would close the list while it is being used, so only do it for a change.
  const same = options.length === driveSelect.options.length &&
    options.every((option, i) => option.isEqualNode(driveSelect.options[i]));
  if (!same) driveSelect.replaceChildren(...options);

  if (drive !== null && drive !== drives.current) {
    for (const entry of tracks.values()) entry.trail?.setLatLngs([]);
    follow.checked = true; // The new drive may be out of sight.
  }
  const changed = drive !== drives.current;
  drive = drives.current;
  if (wantedDrive === drive || performance.now() > wantedUntil) wantedDrive = null;
  if (changed || !same || wantedDrive === null) driveSelect.value = wantedDrive ?? drive;
}
driveSelect.addEventListener("change", () => {
  if (liveSocket?.readyState !== WebSocket.OPEN) {
    driveSelect.value = drive;
    return;
  }
  wantedDrive = driveSelect.value;
  wantedUntil = performance.now() + 5000;
  liveSocket.send(JSON.stringify({ drive: wantedDrive }));
});

// ---- Metrics panel ----
const CHART = { width: 292, height: 40, top: 2, seconds: 300 };
const metricsPanel = document.getElementById("metrics");
const drawer = document.getElementById("drawer");
const drawerToggle = document.getElementById("drawer-toggle");
const mapElement = document.getElementById("map");
const health = document.getElementById("health");
const readout = document.getElementById("readout");
const chartCursor = document.getElementById("cursor");
const chart = document.querySelector("#chart svg");
let rates = []; // {at: ms, rate}
let pointerX = null; // in chart units, while hovering

// On wide screens the map gives up the space, so that "follow" still centres the visible part.
// It shrinks after the drawer has slid over it and grows before the drawer leaves, so no gap shows.
const wide = matchMedia("(min-width: 701px)");
function fitMap() {
  const inset = wide.matches && drawer.classList.contains("open") ? `${drawer.offsetWidth}px` : "0";
  if (mapElement.style.left === inset) return;
  mapElement.style.left = inset;
  map.invalidateSize({ animate: false });
}

function setDrawer(open) {
  drawer.classList.toggle("open", open);
  metricsPanel.inert = !open; // Keeps hidden content away from the keyboard and screen readers.
  drawerToggle.textContent = open ? "‹" : "›";
  drawerToggle.title = open ? "Hide metrics" : "Show metrics";
  drawerToggle.setAttribute("aria-label", drawerToggle.title);
  drawerToggle.setAttribute("aria-expanded", open);
  if (!open) fitMap();
}
drawerToggle.addEventListener("click", () => {
  const open = !drawer.classList.contains("open");
  setDrawer(open);
  localStorage.setItem("metrics", open ? "on" : "off");
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) fitMap();
});
drawer.addEventListener("transitionend", (event) => { if (event.target === drawer) fitMap(); });
wide.addEventListener("change", fitMap);

// Open by default, except on small screens, where it would cover the map.
const saved = localStorage.getItem("metrics");
setDrawer(saved === null ? wide.matches : saved === "on");
fitMap();

function stat(name, text) {
  document.querySelector(`[data-stat="${name}"]`).textContent = text;
}
const fixed = (value, digits) => value === null ? "–" : value.toFixed(digits);

function duration(seconds) {
  const two = (n) => String(Math.floor(n)).padStart(2, "0");
  return `${Math.floor(seconds / 3600)}:${two(seconds / 60 % 60)}:${two(seconds % 60)}`;
}

function showStatus(status) {
  metricsPanel.classList.remove("offline");
  health.className = status.healthy ? "" : "bad";
  health.textContent = status.healthy ? "✓ Healthy" :
    status.gps_fix_age_seconds === null ? "⚠ No GPS fix yet" : "⚠ GPS fix lost";
  stat("rate", fixed(status.send_rate_hz, 1));
  stat("age", fixed(status.gps_fix_age_seconds, 1));
  const detecting = status.detector_fps !== null;
  stat("fps", detecting ? fixed(status.detector_fps, 1) : "Off");
  document.getElementById("fps-unit").hidden = !detecting;
  for (const [kind, latency] of Object.entries(status.latency_seconds)) {
    for (const p of ["p50", "p95"]) {
      stat(`${kind}-${p}`, latency ? `${(latency[p] * 1000).toFixed(1)} ms` : "–");
    }
  }
  for (const [kind, count] of Object.entries(status.sent)) stat(`sent-${kind}`, count.toLocaleString());
  for (const [reason, count] of Object.entries(status.dropped)) stat(`dropped-${reason}`, count.toLocaleString());
  stat("nmea", status.nmea_errors.toLocaleString());
  stat("detector-failures", status.detector_failures.toLocaleString());
  offerVideo(status.video);
  showDrives(status.drives);
  stat("uptime", duration(status.uptime_seconds));

  const now = performance.now();
  rates.push({ at: now, rate: status.send_rate_hz });
  rates = rates.filter((r) => r.at >= now - CHART.seconds * 1000);
  drawChart();
}

function drawChart() {
  const now = rates.at(-1).at;
  const peak = Math.max(...rates.map((r) => r.rate));
  const top = Math.max(1, peak); // Keeps an idle bridge's line at the bottom.
  let path = "";
  rates.forEach((r, i) => {
    r.x = CHART.width * (1 - (now - r.at) / (CHART.seconds * 1000));
    const y = CHART.top + CHART.height * (1 - r.rate / top);
    // Leave a gap, rather than draw a line, across time spent disconnected.
    const joined = i > 0 && r.at - rates[i - 1].at < 5000;
    path += `${joined ? "L" : "M"}${r.x.toFixed(1)} ${y.toFixed(1)}`;
  });
  document.getElementById("spark").setAttribute("d", path);

  if (pointerX === null) {
    chartCursor.setAttribute("visibility", "hidden");
    readout.textContent = `peak ${peak.toFixed(1)}`;
    return;
  }
  const nearest = rates.reduce((a, b) => Math.abs(b.x - pointerX) < Math.abs(a.x - pointerX) ? b : a);
  chartCursor.setAttribute("visibility", "visible");
  chartCursor.setAttribute("x1", nearest.x);
  chartCursor.setAttribute("x2", nearest.x);
  readout.textContent = `${nearest.rate.toFixed(1)} msg/s, ${Math.round((now - nearest.at) / 1000)} s ago`;
}
chart.addEventListener("pointermove", (event) => {
  const box = chart.getBoundingClientRect();
  pointerX = (event.clientX - box.left) / box.width * CHART.width;
  if (rates.length) drawChart();
});
chart.addEventListener("pointerleave", () => {
  pointerX = null;
  if (rates.length) drawChart();
});

function connect() {
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  liveSocket = socket;
  let synced = false;
  socket.onopen = () => {
    statusLine.className = "";
    statusLine.textContent = "Connected, waiting for tracks";
  };
  socket.onmessage = (event) => {
    const messages = JSON.parse(event.data);
    if (!Array.isArray(messages)) { // Track changes are a list, bridge status is an object.
      showStatus(messages);
      return;
    }
    if (!synced) {
      // The first batch is a full snapshot, so anything it lacks was deleted while we were away.
      synced = true;
      const current = new Set(messages.map((m) => m.uid));
      for (const uid of [...tracks.keys()]) if (!current.has(uid)) remove(uid);
    }
    for (const message of messages) {
      if (message.kind === "delete") remove(message.uid);
      else update(message);
    }
    statusLine.textContent = `Live · ${tracks.size} track${tracks.size === 1 ? "" : "s"}`;
  };
  socket.onclose = () => {
    statusLine.className = "down";
    statusLine.textContent = "Disconnected, retrying…";
    metricsPanel.classList.add("offline");
    health.className = "bad";
    health.textContent = "⚠ Disconnected";
    setTimeout(connect, 2000);
  };
}
// video.js is loaded by then.
addEventListener("DOMContentLoaded", connect);
