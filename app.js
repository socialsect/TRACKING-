(() => {
  "use strict";

  // ----- Constants -----
  const VIDEO_WIDTH = 1280;
  const VIDEO_HEIGHT = 720;

  // ROI: centered rectangle in the lower half of the frame (where the putter head should move)
  const ROI = {
    x: Math.floor(VIDEO_WIDTH * 0.2),
    y: Math.floor(VIDEO_HEIGHT * 0.45),
    width: Math.floor(VIDEO_WIDTH * 0.6),
    height: Math.floor(VIDEO_HEIGHT * 0.35)
  };

  // Horizontal reference line (impact line) across the middle of ROI
  const REFERENCE_LINE_Y = ROI.y + Math.floor(ROI.height * 0.5);

  const BACKGROUND_FRAMES_REQUIRED = 20;
  const FRAME_INTERVAL_MS = 1000 / 30; // ≈ 30 FPS

  const THRESHOLD = 30; // grayscale diff threshold (0-255)
  const MIN_PUTTER_AREA = Math.floor((ROI.width * ROI.height) * 0.001);
  const MAX_PUTTER_AREA = Math.floor((ROI.width * ROI.height) * 0.15);
  const MIN_ASPECT_RATIO = 0.3;
  const MAX_ASPECT_RATIO = 4.0;

  const EMA_ALPHA = 0.35;

  const STATE = {
    IDLE: "IDLE",
    ARMED: "ARMED",
    WAIT_FOR_MOTION: "WAIT_FOR_MOTION",
    RECORDING: "RECORDING",
    RESULT: "RESULT"
  };

  const MAX_RECORDING_MS = 2000;
  const STILL_FRAMES_TO_END = 8;
  const MIN_POINTS_FOR_SEGMENT = 5;
  const MIN_POINTS_FOR_STROKE = 2 * MIN_POINTS_FOR_SEGMENT + 2;

  // Curvature thresholds (in inverse pixels) for segment classification
  // These are tuned relative to ROI width so they are resolution-robust.
  const STRAIGHT_THR = 1 / (ROI.width * 6); // effectively very large radius
  const SLIGHT_ARC_THR = 1 / (ROI.width * 2); // stronger curvature than this is "Strong Arc"

  // Lighting guardrails
  const MAX_BRIGHTNESS_VARIANCE = 900; // heuristic
  const MIN_MEAN_BRIGHTNESS = 40;
  const MAX_MEAN_BRIGHTNESS = 215;

  // ----- DOM Elements -----
  const video = document.getElementById("video");
  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");
  const cameraSelect = document.getElementById("cameraSelect");
  const armButton = document.getElementById("armButton");
  const restartButton = document.getElementById("restartButton");
  const stateIndicator = document.getElementById("statusBadge");
  const lightingWarningEl = document.getElementById("lightingWarning");
  const classificationEl = document.getElementById("classification");
  const confidenceEl = document.getElementById("confidence");
  const resultOverlay = document.getElementById("resultOverlay");

  // Offscreen canvas for processing
  const procCanvas = document.createElement("canvas");
  procCanvas.width = VIDEO_WIDTH;
  procCanvas.height = VIDEO_HEIGHT;
  const procCtx = procCanvas.getContext("2d");

  // Ensure visible canvas matches processing resolution
  canvas.width = VIDEO_WIDTH;
  canvas.height = VIDEO_HEIGHT;
  if (video) {
    video.width = VIDEO_WIDTH;
    video.height = VIDEO_HEIGHT;
  }

  // ----- State Variables -----
  let currentState = STATE.IDLE;
  let mediaStream = null;
  let animationHandle = null;
  let lastFrameTime = 0;

  let backgroundFrames = [];
  let backgroundModel = null; // Uint8Array of grayscale ROI pixels

  let strokePoints = []; // { x, y, t }
  let smoothedCentroid = null; // { x, y }
  let lastCentroid = null;
  let recordingStartTime = 0;
  let stillFrameCounter = 0;

  let frozenFrameImageData = null; // the background frame used for result view

  let lightingStatsWindow = []; // rolling window of brightness for guardrails

  // ----- Utility -----
  function setState(next) {
    currentState = next;
    stateIndicator.textContent = next;

    // Toggle result overlay visibility based on state
    if (resultOverlay) {
      if (next === STATE.RESULT) {
        resultOverlay.classList.remove("hidden");
      } else {
        resultOverlay.classList.add("hidden");
      }
    }
  }

  function logWarning(msg) {
    lightingWarningEl.textContent = msg || "";
  }

  function clearResults() {
    classificationEl.textContent = "—";
    confidenceEl.textContent = "—";
  }

  function drawBaseFrame() {
    if (!video.videoWidth || !video.videoHeight) return;
    // Draw ROI
    ctx.save();
    ctx.strokeStyle = "rgba(34, 197, 94, 0.9)";
    ctx.lineWidth = 3;
    ctx.setLineDash([8, 6]);
    ctx.strokeRect(ROI.x, ROI.y, ROI.width, ROI.height);

    // Draw reference line
    ctx.setLineDash([]);
    ctx.strokeStyle = "rgba(244, 244, 245, 0.9)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(ROI.x, REFERENCE_LINE_Y);
    ctx.lineTo(ROI.x + ROI.width, REFERENCE_LINE_Y);
    ctx.stroke();

    ctx.restore();
  }

  function getROIGrayscale(imageData) {
    const { data, width } = imageData;
    const roiData = new Uint8Array(ROI.width * ROI.height);
    let idx = 0;
    for (let j = 0; j < ROI.height; j++) {
      const y = ROI.y + j;
      for (let i = 0; i < ROI.width; i++) {
        const x = ROI.x + i;
        const offset = (y * width + x) * 4;
        const r = data[offset];
        const g = data[offset + 1];
        const b = data[offset + 2];
        // Simple luminance approximation
        const gray = (0.299 * r + 0.587 * g + 0.114 * b) | 0;
        roiData[idx++] = gray;
      }
    }
    return roiData;
  }

  function computeBrightnessStats(grayROI) {
    const n = grayROI.length;
    let sum = 0;
    for (let i = 0; i < n; i++) sum += grayROI[i];
    const mean = sum / n;
    let varSum = 0;
    for (let i = 0; i < n; i++) {
      const d = grayROI[i] - mean;
      varSum += d * d;
    }
    const variance = varSum / n;
    return { mean, variance };
  }

  function medianOfArray(values) {
    const arr = values.slice().sort((a, b) => a - b);
    const mid = Math.floor(arr.length / 2);
    if (arr.length % 2 === 0) {
      return (arr[mid - 1] + arr[mid]) / 2;
    }
    return arr[mid];
  }

  function buildBackgroundModel() {
    const nFrames = backgroundFrames.length;
    if (nFrames === 0) return null;
    const len = backgroundFrames[0].length;
    const model = new Uint8Array(len);
    const column = new Array(nFrames);
    for (let i = 0; i < len; i++) {
      for (let f = 0; f < nFrames; f++) {
        column[f] = backgroundFrames[f][i];
      }
      model[i] = medianOfArray(column);
    }
    return model;
  }

  function buildForegroundMask(grayROI) {
    const len = grayROI.length;
    const mask = new Uint8Array(len);
    for (let i = 0; i < len; i++) {
      const diff = Math.abs(grayROI[i] - backgroundModel[i]);
      mask[i] = diff > THRESHOLD ? 1 : 0;
    }
    return mask;
  }

  function erode(mask, width, height) {
    const out = new Uint8Array(mask.length);
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        let ok = 1;
        const idx = y * width + x;
        for (let j = -1; j <= 1; j++) {
          for (let i = -1; i <= 1; i++) {
            const ii = (y + j) * width + (x + i);
            if (!mask[ii]) {
              ok = 0;
              j = 2;
              break;
            }
          }
        }
        out[idx] = ok;
      }
    }
    return out;
  }

  function dilate(mask, width, height) {
    const out = new Uint8Array(mask.length);
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        let any = 0;
        const idx = y * width + x;
        for (let j = -1; j <= 1; j++) {
          for (let i = -1; i <= 1; i++) {
            const ii = (y + j) * width + (x + i);
            if (mask[ii]) {
              any = 1;
              j = 2;
              break;
            }
          }
        }
        out[idx] = any;
      }
    }
    return out;
  }

  function findContours(mask, width, height) {
    const visited = new Uint8Array(mask.length);
    const contours = [];
    const stack = [];

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = y * width + x;
        if (!mask[idx] || visited[idx]) continue;

        let area = 0;
        let sumX = 0;
        let sumY = 0;
        let minX = x;
        let maxX = x;
        let minY = y;
        let maxY = y;

        stack.length = 0;
        stack.push(idx);
        visited[idx] = 1;

        while (stack.length) {
          const cur = stack.pop();
          const cy = (cur / width) | 0;
          const cx = cur % width;

          area++;
          sumX += cx;
          sumY += cy;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;

          const neighbors = [
            cur - 1,
            cur + 1,
            cur - width,
            cur + width
          ];
          for (let k = 0; k < 4; k++) {
            const nIdx = neighbors[k];
            if (nIdx < 0 || nIdx >= mask.length) continue;
            if (visited[nIdx] || !mask[nIdx]) continue;
            visited[nIdx] = 1;
            stack.push(nIdx);
          }
        }

        const w = maxX - minX + 1;
        const h = maxY - minY + 1;
        contours.push({
          area,
          bbox: { x: minX, y: minY, width: w, height: h },
          centroid: { x: sumX / area, y: sumY / area }
        });
      }
    }
    return contours;
  }

  function selectBestContour(contours) {
    if (contours.length === 0) return null;
    let best = null;
    let bestScore = -Infinity;
    for (const c of contours) {
      if (c.area < MIN_PUTTER_AREA || c.area > MAX_PUTTER_AREA) continue;
      const { width, height } = c.bbox;
      const aspect = width / height;
      if (aspect < MIN_ASPECT_RATIO || aspect > MAX_ASPECT_RATIO) continue;

      // Heuristic: prefer larger, more central contours
      const centerX = c.bbox.x + width / 2;
      const centerY = c.bbox.y + height / 2;
      const dx = Math.abs(centerX - ROI.width / 2);
      const dy = Math.abs(centerY - (REFERENCE_LINE_Y - ROI.y));
      const distPenalty = dx * 0.5 + dy;
      const score = c.area - distPenalty;
      if (score > bestScore) {
        bestScore = score;
        best = c;
      }
    }
    return best;
  }

  function applyEma(current, previous) {
    if (!previous) return current;
    return {
      x: EMA_ALPHA * current.x + (1 - EMA_ALPHA) * previous.x,
      y: EMA_ALPHA * current.y + (1 - EMA_ALPHA) * previous.y
    };
  }

  function distance(a, b) {
    const dx = a.x - b.x;
    const dy = a.y - b.y;
    return Math.sqrt(dx * dx + dy * dy);
  }

  function fitCircleLeastSquares(points) {
    const n = points.length;
    if (n < 3) return null;

    let sumX = 0,
      sumY = 0,
      sumX2 = 0,
      sumY2 = 0,
      sumXY = 0,
      sumX3 = 0,
      sumY3 = 0,
      sumX2Y = 0,
      sumXY2 = 0;

    for (let i = 0; i < n; i++) {
      const x = points[i].x;
      const y = points[i].y;
      const x2 = x * x;
      const y2 = y * y;
      sumX += x;
      sumY += y;
      sumX2 += x2;
      sumY2 += y2;
      sumXY += x * y;
      sumX3 += x2 * x;
      sumY3 += y2 * y;
      sumX2Y += x2 * y;
      sumXY2 += x * y2;
    }

    // Solve linear system for circle parameters using standard algebraic fit
    const C = n * sumX2 - sumX * sumX;
    const D = n * sumXY - sumX * sumY;
    const E = n * (sumX3 + sumXY2) - (sumX2 + sumY2) * sumX;
    const G = n * sumY2 - sumY * sumY;
    const H = n * (sumX2Y + sumY3) - (sumX2 + sumY2) * sumY;
    const denominator = 2 * (C * G - D * D);
    if (Math.abs(denominator) < 1e-8) return null;

    const a = (E * G - D * H) / denominator;
    const b = (C * H - D * E) / denominator;
    const centerX = a;
    const centerY = b;
    const radius =
      Math.sqrt(
        (sumX2 + sumY2 - 2 * a * sumX - 2 * b * sumY) / n + a * a + b * b
      ) || 0;

    if (!isFinite(radius) || radius <= 0) return null;

    // Compute simple residual-based confidence
    let residualSum = 0;
    for (let i = 0; i < n; i++) {
      const dx = points[i].x - centerX;
      const dy = points[i].y - centerY;
      const r = Math.sqrt(dx * dx + dy * dy);
      const dr = r - radius;
      residualSum += dr * dr;
    }
    const meanResidual = Math.sqrt(residualSum / n);

    return {
      centerX,
      centerY,
      radius,
      meanResidual
    };
  }

  function classifyArc(points) {
    // Deprecated: kept for backward-compatibility if needed.
    // Stroke classification is now handled by segment-based logic below.
    return {
      label: "Straight",
      confidence: 0
    };
  }

  // ----- Stroke Segmentation + Classification Helpers -----

  /**
   * Split stroke into two segments:
   *  - Segment A: from stroke start to mid-stroke
   *  - Segment B: from mid-stroke to stroke end
   *
   * Mid-stroke is chosen as the sample with maximum Euclidean displacement
   * from the starting point (stable and deterministic in practice).
   */
  function segmentStrokePoints(points) {
    if (!points || points.length < MIN_POINTS_FOR_STROKE) {
      return {
        segmentA: points || [],
        segmentB: [],
        valid: false
      };
    }

    const start = points[0];
    let maxDist = -1;
    let maxIdx = 1;
    for (let i = 1; i < points.length; i++) {
      const dx = points[i].x - start.x;
      const dy = points[i].y - start.y;
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d > maxDist) {
        maxDist = d;
        maxIdx = i;
      }
    }

    // Guardrails: ensure both segments have enough points
    if (maxIdx < MIN_POINTS_FOR_SEGMENT || points.length - maxIdx < MIN_POINTS_FOR_SEGMENT) {
      return {
        segmentA: points.slice(),
        segmentB: [],
        valid: false
      };
    }

    const segmentA = points.slice(0, maxIdx + 1);
    const segmentB = points.slice(maxIdx);
    return {
      segmentA,
      segmentB,
      valid: true
    };
  }

  /**
   * Classify curvature of a segment into:
   *  - "Straight"
   *  - "Slight Arc"
   *  - "Strong Arc"
   *
   * Also returns a segment tracking quality in [0,1] based on circle fit residuals
   * and sample count; curvature magnitude is kept internal only.
   */
  function classifySegmentCurvature(segmentPoints) {
    if (!segmentPoints || segmentPoints.length < MIN_POINTS_FOR_SEGMENT) {
      return {
        label: "Straight",
        quality: 0.2
      };
    }

    const circle = fitCircleLeastSquares(segmentPoints);
    if (!circle) {
      return {
        label: "Straight",
        quality: 0.3
      };
    }

    const curvature = 1 / circle.radius;
    const curvatureMag = Math.abs(curvature);

    let label;
    if (curvatureMag < STRAIGHT_THR) {
      label = "Straight";
    } else if (curvatureMag < SLIGHT_ARC_THR) {
      label = "Slight Arc";
    } else {
      label = "Strong Arc";
    }

    // Residual-based quality, normalized to [0,1]
    const typicalScale = ROI.width * 0.6;
    const residualQuality = Math.max(
      0,
      1 - circle.meanResidual / (typicalScale * 0.02)
    );
    const pointFactor = Math.min(1, segmentPoints.length / 30);
    const quality = Math.max(0, Math.min(1, residualQuality * pointFactor));

    return { label, quality };
  }

  /**
   * Map segment classifications (A, B) to the final stroke label.
   * Allowed outputs:
   *  - "Straight"
   *  - "Slight Arc"
   *  - "Strong Arc"
   *  - "Slight Arc → Straight"
   *  - "Straight → Slight Arc"
   *  - "Strong Arc → Straight"
   *  - "Straight → Strong Arc"
   *
   * If segments disagree in a way not covered explicitly (e.g. Slight vs Strong),
   * we fall back to the stronger arc interpretation while staying within the
   * allowed label set.
   */
  function mapFinalArcLabel(labelA, labelB) {
    if (labelA === "Straight" && labelB === "Straight") return "Straight";
    if (labelA === "Slight Arc" && labelB === "Slight Arc") return "Slight Arc";
    if (labelA === "Strong Arc" && labelB === "Strong Arc") return "Strong Arc";

    if (labelA === "Slight Arc" && labelB === "Straight") return "Slight Arc → Straight";
    if (labelA === "Straight" && labelB === "Slight Arc") return "Straight → Slight Arc";

    if (labelA === "Strong Arc" && labelB === "Straight") return "Strong Arc → Straight";
    if (labelA === "Straight" && labelB === "Strong Arc") return "Straight → Strong Arc";

    // Mixed non-straight segments: prefer the stronger arc interpretation
    const hasStrong = labelA === "Strong Arc" || labelB === "Strong Arc";
    return hasStrong ? "Strong Arc" : "Slight Arc";
  }

  /**
   * Full stroke classification using segment-based curvature.
   * Returns:
   *  - final label within allowed set
   *  - overall trackingQuality in [0,1]
   */
  function classifyStroke(points) {
    if (!points || points.length < MIN_POINTS_FOR_STROKE) {
      return {
        label: "Straight",
        trackingQuality: 0.2
      };
    }

    const { segmentA, segmentB, valid } = segmentStrokePoints(points);

    if (!valid || !segmentB.length) {
      // Force conservative classification when segmentation is unreliable
      return {
        label: "Straight",
        trackingQuality: 0.3
      };
    }

    const segA = classifySegmentCurvature(segmentA);
    const segB = classifySegmentCurvature(segmentB);

    const finalLabel = mapFinalArcLabel(segA.label, segB.label);

    // Overall tracking quality: conservative minimum of segments,
    // modulated by total sample count.
    const baseQuality = Math.min(segA.quality, segB.quality);
    const pointFactor = Math.min(1, points.length / 50);
    const trackingQuality = Math.max(0, Math.min(1, baseQuality * pointFactor));

    return {
      label: finalLabel,
      trackingQuality
    };
  }

  // ----- Result Rendering Helpers -----

  function renderGhostTrail(points) {
    if (!points || points.length === 0) return;

    for (let i = 0; i < points.length; i++) {
      const t = i / (points.length - 1 || 1);
      // Older points: lower opacity, newer points: higher opacity
      const alpha = 0.15 + 0.55 * t;
      const p = points[i];
      ctx.fillStyle = `rgba(251, 191, 36, ${alpha.toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 6, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function renderStrokePath(points) {
    if (!points || points.length === 0) return;

    ctx.beginPath();
    ctx.lineWidth = 4;
    ctx.strokeStyle = "rgba(249, 250, 251, 0.98)";
    for (let i = 0; i < points.length; i++) {
      const p = points[i];
      if (i === 0) {
        ctx.moveTo(p.x, p.y);
      } else {
        ctx.lineTo(p.x, p.y);
      }
    }
    ctx.stroke();
  }

  function drawStrokeResult(points, classification) {
    if (!frozenFrameImageData) return;

    // 1) Frozen background only (no live video in result view)
    ctx.putImageData(frozenFrameImageData, 0, 0);

    if (!points || points.length === 0) return;

    ctx.save();
    // 2) Ghost trail (semi-transparent points along the path)
    renderGhostTrail(points);

    // 3) Main stroke path polyline (high contrast, thicker line)
    renderStrokePath(points);

    // 4) ROI + reference line overlay
    drawBaseFrame();

    ctx.restore();

    classificationEl.textContent = classification.label;
    confidenceEl.textContent = `${(
      classification.trackingQuality * 100
    ).toFixed(0)}%`;
  }

  function resetBackgroundModel() {
    backgroundFrames = [];
    backgroundModel = null;
  }

  function resetStroke() {
    strokePoints = [];
    smoothedCentroid = null;
    lastCentroid = null;
    recordingStartTime = 0;
    stillFrameCounter = 0;
    frozenFrameImageData = null;
  }

  // ----- Camera Handling -----
  async function enumerateCameras() {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = devices.filter(
        (d) => d.kind === "videoinput"
      );

      cameraSelect.innerHTML = "";
      videoInputs.forEach((device, index) => {
        const opt = document.createElement("option");
        opt.value = device.deviceId;
        opt.textContent =
          device.label ||
          `Camera ${index + 1}`;
        cameraSelect.appendChild(opt);
      });

      if (!videoInputs.length) {
        logWarning("No camera devices found.");
      }

      const savedId = localStorage.getItem("putterAnalyzerCameraId");
      if (savedId) {
        const hasSaved = videoInputs.some(
          (d) => d.deviceId === savedId
        );
        if (hasSaved) {
          cameraSelect.value = savedId;
        }
      }
    } catch (err) {
      console.error("enumerateDevices error", err);
      logWarning("Unable to list cameras. Check browser permissions.");
    }
  }

  async function startStream(deviceId) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      logWarning("getUserMedia not supported in this browser.");
      return;
    }

    try {
      if (mediaStream) {
        mediaStream.getTracks().forEach((t) => t.stop());
        mediaStream = null;
      }

      const constraints = {
        video: {
          deviceId: deviceId ? { exact: deviceId } : undefined,
          width: { ideal: VIDEO_WIDTH },
          height: { ideal: VIDEO_HEIGHT }
        },
        audio: false
      };

      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      mediaStream = stream;
      video.srcObject = stream;
      logWarning("");
      localStorage.setItem("putterAnalyzerCameraId", deviceId || "");
    } catch (err) {
      console.error("getUserMedia error", err);
      logWarning("Unable to access camera. Check permissions and device.");
    }
  }

  function stopStream() {
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
  }

  // ----- Stroke State Machine -----
  function armBackground() {
    resetBackgroundModel();
    resetStroke();
    clearResults();
    lightingStatsWindow = [];
    setState(STATE.ARMED);
  }

  function restart() {
    armBackground();
    setState(STATE.ARMED);
  }

  function handleFrame(timestamp) {
    animationHandle = requestAnimationFrame(handleFrame);
    if (!video.videoWidth || !video.videoHeight) return;

    if (timestamp - lastFrameTime < FRAME_INTERVAL_MS) {
      return;
    }
    lastFrameTime = timestamp;

    // Draw video frame into processing canvas
    procCtx.drawImage(video, 0, 0, VIDEO_WIDTH, VIDEO_HEIGHT);
    const fullFrame = procCtx.getImageData(0, 0, VIDEO_WIDTH, VIDEO_HEIGHT);
    const grayROI = getROIGrayscale(fullFrame);

    // Update brightness stats window for guardrails
    const stats = computeBrightnessStats(grayROI);
    lightingStatsWindow.push(stats);
    if (lightingStatsWindow.length > 30) {
      lightingStatsWindow.shift();
    }

    if (currentState === STATE.ARMED) {
      // Build rolling background model
      if (backgroundFrames.length < BACKGROUND_FRAMES_REQUIRED) {
        backgroundFrames.push(grayROI);
        logWarning(
          `Capturing background (${backgroundFrames.length}/${BACKGROUND_FRAMES_REQUIRED})...`
        );
        if (backgroundFrames.length === BACKGROUND_FRAMES_REQUIRED) {
          const { mean, variance } = computeBrightnessStats(grayROI);
          if (
            variance > MAX_BRIGHTNESS_VARIANCE ||
            mean < MIN_MEAN_BRIGHTNESS ||
            mean > MAX_MEAN_BRIGHTNESS
          ) {
            logWarning(
              "Lighting unstable or too dark/bright. Adjust and re-arm."
            );
            resetBackgroundModel();
            return;
          }
          backgroundModel = buildBackgroundModel();
          if (!backgroundModel) {
            logWarning("Failed to build background model. Re-arm.");
            resetBackgroundModel();
            return;
          }
          logWarning("");
          setState(STATE.WAIT_FOR_MOTION);
        }
      }
    }

    if (!backgroundModel) {
      // Always draw guides while waiting
      drawBaseFrame();
      return;
    }

    // Build foreground mask and process contours
    let mask = buildForegroundMask(grayROI);
    mask = erode(mask, ROI.width, ROI.height);
    mask = dilate(mask, ROI.width, ROI.height);

    const contours = findContours(mask, ROI.width, ROI.height);
    const best = selectBestContour(contours);

    let currentCentroidWorld = null;
    if (best) {
      currentCentroidWorld = {
        x: ROI.x + best.centroid.x,
        y: ROI.y + best.centroid.y
      };
      smoothedCentroid = applyEma(currentCentroidWorld, smoothedCentroid);
    } else {
      smoothedCentroid = applyEma(
        lastCentroid || { x: ROI.x + ROI.width / 2, y: REFERENCE_LINE_Y },
        smoothedCentroid
      );
    }

    // Stroke state transitions
    if (currentState === STATE.WAIT_FOR_MOTION) {
      // Detect motion by total foreground area
      const totalArea = contours.reduce((acc, c) => acc + c.area, 0);
      const motionAreaThreshold = MIN_PUTTER_AREA * 0.7;
      if (totalArea > motionAreaThreshold && currentCentroidWorld) {
        resetStroke();
        recordingStartTime = performance.now();
        frozenFrameImageData = fullFrame;
        setState(STATE.RECORDING);
        strokePoints.push({
          x: currentCentroidWorld.x,
          y: currentCentroidWorld.y,
          t: 0
        });
        lastCentroid = currentCentroidWorld;
        stillFrameCounter = 0;
      }
    } else if (currentState === STATE.RECORDING) {
      const now = performance.now();
      const elapsed = now - recordingStartTime;
      if (currentCentroidWorld) {
        const motionDist = lastCentroid
          ? distance(currentCentroidWorld, lastCentroid)
          : 0;
        const t = elapsed;
        strokePoints.push({
          x: currentCentroidWorld.x,
          y: currentCentroidWorld.y,
          t
        });
        if (motionDist < 1.5) {
          stillFrameCounter++;
        } else {
          stillFrameCounter = 0;
        }
        lastCentroid = currentCentroidWorld;
      } else {
        stillFrameCounter++;
      }

      if (stillFrameCounter >= STILL_FRAMES_TO_END || elapsed >= MAX_RECORDING_MS) {
        setState(STATE.RESULT);
        const classification = classifyStroke(strokePoints);
        drawStrokeResult(strokePoints, classification);
        restartButton.disabled = false;
      }
    }

    // Live overlay during non-result states
    if (currentState !== STATE.RESULT) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      drawBaseFrame();

      // Visualize current centroid
      if (currentCentroidWorld) {
        ctx.save();
        ctx.fillStyle = "rgba(251, 191, 36, 0.95)";
        ctx.beginPath();
        ctx.arc(currentCentroidWorld.x, currentCentroidWorld.y, 7, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }
  }

  function initUi() {
    armButton.addEventListener("click", () => {
      armBackground();
      restartButton.disabled = true;
    });

    restartButton.addEventListener("click", () => {
      restart();
      restartButton.disabled = true;
    });

    cameraSelect.addEventListener("change", () => {
      const deviceId = cameraSelect.value || undefined;
      startStream(deviceId);
    });
  }

  async function init() {
    setState(STATE.IDLE);
    clearResults();
    await enumerateCameras();
    initUi();

    const initialDeviceId = cameraSelect.value || undefined;
    await startStream(initialDeviceId);

    if (animationHandle !== null) {
      cancelAnimationFrame(animationHandle);
    }
    animationHandle = requestAnimationFrame(handleFrame);
  }

  window.addEventListener("beforeunload", () => {
    stopStream();
  });

  window.addEventListener("load", () => {
    init().catch((err) => {
      console.error("Initialization error", err);
      logWarning("Initialization failed. See console for details.");
    });
  });
})();

