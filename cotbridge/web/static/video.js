"use strict";

// Camera view. The bridge only encodes video while a page is connected, so the socket is closed
// whenever the view is hidden.

const videoPanel = document.getElementById("video");
const videoToggle = document.getElementById("video-toggle");
const videoBody = document.getElementById("video-body");
const frameCanvas = document.getElementById("frame");
const frameContext = frameCanvas.getContext("2d");
let videoSocket = null;
let drawing = false;

// Called with every status message. There is no video if detection is off or it was disabled.
function offerVideo(available) {
  if (videoPanel.hidden !== available) return;
  videoPanel.hidden = !available;
  updateVideo();
}

function setVideoOpen(open) {
  videoPanel.classList.toggle("open", open);
  videoBody.inert = !open;
  videoToggle.textContent = open ? "Camera ⌄" : "Camera ⌃";
  videoToggle.title = open ? "Hide camera" : "Show camera";
  videoToggle.setAttribute("aria-label", videoToggle.title);
  videoToggle.setAttribute("aria-expanded", open);
  updateVideo();
}

function updateVideo() {
  const open = !videoPanel.hidden && videoPanel.classList.contains("open");
  document.getElementById("panel").classList.toggle("above-video", open && wide.matches);
  const wanted = open && !document.hidden;
  if (wanted && !videoSocket) connectVideo();
  if (!wanted && videoSocket) {
    const socket = videoSocket;
    videoSocket = null;
    socket.close();
  }
}

function connectVideo() {
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/video`);
  videoSocket = socket;
  socket.binaryType = "arraybuffer";
  socket.onmessage = async (event) => {
    if (drawing) return; // Skip frames that arrive faster than this browser can draw.
    drawing = true;
    try {
      await drawFrame(event.data);
    } finally {
      drawing = false;
    }
  };
  socket.onclose = () => {
    if (videoSocket !== socket) return; // Closed on purpose.
    videoSocket = null;
    setTimeout(updateVideo, 2000);
  };
}

// Format: JSON length (4 bytes, big endian), JSON, JPEG. Coordinates are fractions of the image.
async function drawFrame(buffer) {
  const length = new DataView(buffer).getUint32(0);
  const { view, objects } = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  const image = await createImageBitmap(new Blob([new Uint8Array(buffer, 4 + length)], { type: "image/jpeg" }));
  const { width, height } = image;
  if (frameCanvas.width !== width || frameCanvas.height !== height) {
    frameCanvas.width = width;
    frameCanvas.height = height;
  }
  const context = frameContext;
  context.drawImage(image, 0, 0);
  image.close();

  context.fillStyle = "rgb(0 0 0 / .4)";
  context.fillRect(0, 0, width, view[0] * height);
  context.fillRect(0, view[1] * height, width, height);

  context.lineWidth = 2;
  context.font = "600 15px system-ui, sans-serif";
  for (const { box, name, placed } of objects) {
    const [left, top, right, bottom] = [box[0] * width, box[1] * height, box[2] * width, box[3] * height];
    context.strokeStyle = placed ? "#f2c200" : "#9aa5af";
    context.strokeRect(left, top, right - left, bottom - top);
    if (!placed) continue; // Distant objects are small and crowded: a box is enough.
    const labelWidth = context.measureText(name).width + 8;
    context.fillStyle = "#f2c200";
    context.fillRect(left - 1, top - 19, labelWidth, 19);
    context.fillStyle = "#16202a";
    context.fillText(name, left + 3, top - 5);
  }
}

videoToggle.addEventListener("click", () => {
  const open = !videoPanel.classList.contains("open");
  setVideoOpen(open);
  localStorage.setItem("video", open ? "on" : "off");
});
document.addEventListener("visibilitychange", updateVideo);
wide.addEventListener("change", updateVideo);

const savedVideo = localStorage.getItem("video");
setVideoOpen(savedVideo === null ? wide.matches : savedVideo === "on");
