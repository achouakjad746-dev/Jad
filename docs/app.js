// Cam Feed AI Classifier — browser version (TensorFlow.js + MobileNet).
(() => {
  const video = document.getElementById("video");
  const overlay = document.getElementById("overlay");
  const ctx = overlay.getContext("2d");
  const statusEl = document.getElementById("status");
  const startBtn = document.getElementById("startBtn");
  const pauseBtn = document.getElementById("pauseBtn");
  const snapBtn = document.getElementById("snapBtn");
  const cameraSelect = document.getElementById("cameraSelect");
  const threshold = document.getElementById("threshold");
  const thresholdVal = document.getElementById("thresholdVal");
  const predList = document.getElementById("predictions");
  const fpsEl = document.getElementById("fps");
  const logEl = document.getElementById("log");

  let model = null;
  let stream = null;
  let running = false;
  let paused = false;
  let lastTop = null;
  let lastFrameTime = performance.now();
  let fpsAvg = 0;

  const setStatus = (msg) => {
    statusEl.innerHTML = msg;
    statusEl.classList.toggle("hidden", !msg);
  };

  threshold.addEventListener("input", () => {
    thresholdVal.textContent = `${threshold.value}%`;
  });

  async function loadModel() {
    if (model) return model;
    if (typeof mobilenet === "undefined" || typeof tf === "undefined") {
      throw new Error("Could not load TensorFlow.js from the CDN. Check your internet connection.");
    }
    setStatus("Loading model…");
    model = await mobilenet.load({ version: 2, alpha: 1.0 });
    return model;
  }

  async function listCameras() {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput");
    const current = stream?.getVideoTracks()[0]?.getSettings().deviceId;
    cameraSelect.innerHTML = "";
    cams.forEach((cam, i) => {
      const opt = document.createElement("option");
      opt.value = cam.deviceId;
      opt.textContent = cam.label || `Camera ${i + 1}`;
      if (cam.deviceId === current) opt.selected = true;
      cameraSelect.appendChild(opt);
    });
    cameraSelect.disabled = cams.length < 2;
  }

  async function startCamera(deviceId) {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    const constraints = {
      audio: false,
      video: deviceId
        ? { deviceId: { exact: deviceId } }
        : { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } },
    };
    stream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = stream;
    await video.play();
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
  }

  function renderPredictions(preds) {
    const min = Number(threshold.value) / 100;
    const shown = preds.filter((p) => p.probability >= min);
    predList.innerHTML = "";
    if (!shown.length) {
      predList.innerHTML = '<li style="list-style:none;color:var(--muted)">Nothing above threshold</li>';
    }
    for (const p of shown) {
      const li = document.createElement("li");
      const pct = (p.probability * 100).toFixed(1);
      li.innerHTML = `<b></b> — ${pct}%<div class="bar"><span style="width:${pct}%"></span></div>`;
      li.querySelector("b").textContent = p.className;
      predList.appendChild(li);
    }

    // Overlay label on the video
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    if (shown.length) {
      const label = `${shown[0].className.split(",")[0]}  ${(shown[0].probability * 100).toFixed(0)}%`;
      ctx.font = "bold 22px system-ui, sans-serif";
      const w = ctx.measureText(label).width + 20;
      ctx.fillStyle = "rgba(0,0,0,0.6)";
      ctx.fillRect(10, 10, w, 36);
      ctx.fillStyle = "#3ecf8e";
      ctx.fillText(label, 20, 36);
    }

    // Log when the top class changes
    const top = shown[0]?.className.split(",")[0] ?? null;
    if (top && top !== lastTop) {
      const li = document.createElement("li");
      li.innerHTML = `${new Date().toLocaleTimeString()} — <b></b> (${(shown[0].probability * 100).toFixed(0)}%)`;
      li.querySelector("b").textContent = top;
      logEl.prepend(li);
      while (logEl.children.length > 50) logEl.lastChild.remove();
    }
    lastTop = top;
  }

  async function loop() {
    if (!running) return;
    if (!paused && video.readyState >= 2) {
      const preds = await model.classify(video, 5);
      renderPredictions(preds);
      const now = performance.now();
      const fps = 1000 / (now - lastFrameTime);
      lastFrameTime = now;
      fpsAvg = fpsAvg ? fpsAvg * 0.9 + fps * 0.1 : fps;
      fpsEl.textContent = `${fpsAvg.toFixed(1)} fps`;
    }
    requestAnimationFrame(loop);
  }

  startBtn.addEventListener("click", async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setStatus("Camera API not available. Use HTTPS (or localhost) in a modern browser.");
      return;
    }
    startBtn.disabled = true;
    try {
      await loadModel();
      setStatus("Requesting camera…");
      await startCamera();
      await listCameras();
      setStatus("");
      running = true;
      pauseBtn.disabled = false;
      snapBtn.disabled = false;
      startBtn.textContent = "Running";
      loop();
    } catch (err) {
      console.error(err);
      setStatus(`Error: ${err.message || err}`);
      startBtn.disabled = false;
    }
  });

  pauseBtn.addEventListener("click", () => {
    paused = !paused;
    pauseBtn.textContent = paused ? "Resume" : "Pause";
    paused ? video.pause() : video.play();
  });

  cameraSelect.addEventListener("change", async () => {
    try {
      await startCamera(cameraSelect.value);
    } catch (err) {
      setStatus(`Error switching camera: ${err.message}`);
    }
  });

  snapBtn.addEventListener("click", () => {
    const c = document.createElement("canvas");
    c.width = video.videoWidth;
    c.height = video.videoHeight;
    const cctx = c.getContext("2d");
    cctx.drawImage(video, 0, 0);
    cctx.drawImage(overlay, 0, 0);
    const a = document.createElement("a");
    a.href = c.toDataURL("image/png");
    a.download = `snapshot-${Date.now()}.png`;
    a.click();
  });
})();
