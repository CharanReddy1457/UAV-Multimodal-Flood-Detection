const imageInput = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const previewWrap = document.getElementById("previewWrap");
const dropzone = document.getElementById("dropzone");
const question = document.getElementById("question");
const analyze = document.getElementById("analyze");
const errorBox = document.getElementById("error");

imageInput.addEventListener("change", () => {
  const file = imageInput.files[0];
  if (!file) return;
  if (file.size > 15 * 1024 * 1024) {
    showError("Image is larger than 15 MB.");
    imageInput.value = "";
    return;
  }
  preview.src = URL.createObjectURL(file);
  previewWrap.classList.remove("hidden");
});

document.getElementById("removeImage").addEventListener("click", () => {
  imageInput.value = "";
  previewWrap.classList.add("hidden");
  preview.src = "";
});

document.querySelectorAll(".quick").forEach(btn => {
  btn.addEventListener("click", () => question.value = btn.textContent);
});

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorBox.textContent = "";
  errorBox.classList.add("hidden");
}

function setText(id, value) {
  document.getElementById(id).textContent =
    value === null || value === undefined ? "—" : value;
}

function setEvidence(id, src) {
  const el = document.getElementById(id);
  el.innerHTML = "";
  if (src) {
    const img = document.createElement("img");
    img.src = src;
    img.alt = "Evidence";
    el.appendChild(img);
  } else {
    el.textContent = "Evidence will appear after model connection";
  }
}

analyze.addEventListener("click", async () => {
  clearError();

  const file = imageInput.files[0];
  const q = question.value.trim();

  if (!file) return showError("Please upload a UAV image.");
  if (!q) return showError("Please enter a question.");

  analyze.disabled = true;
  analyze.querySelector("span:first-child").textContent = "Analyzing…";

  const data = new FormData();
  data.append("image", file);
  data.append("question", q);

  try {
    const response = await fetch("/analyze", { method: "POST", body: data });
    const result = await response.json();

    if (!response.ok) throw new Error(result.detail || "Analysis failed.");

    document.getElementById("emptyState").classList.add("hidden");
    document.getElementById("result").classList.remove("hidden");

    setText("answer", result.answer);
    setText("confidence", result.confidence ? `${Number(result.confidence).toFixed(2)}%` : "—");

    const m = result.metrics || {};
    setText("waterCoverage", m.water_coverage == null ? null : `${Number(m.water_coverage).toFixed(2)}%`);
    setText("waterAttention", m.water_attention == null ? null : `${Number(m.water_attention).toFixed(2)}%`);
    setText("houses", m.houses);
    setText("roads", m.roads);
    setText("vehicles", m.vehicles);

    const e = result.evidence || {};
    setEvidence("originalEvidence", e.original);
    setEvidence("waterEvidence", e.water_mask);
    setEvidence("yoloEvidence", e.yolo);
    setEvidence("gradcamEvidence", e.gradcam);

    setText("explanation", result.explanation || "The analysis result is shown above. Visual evidence is provided from the trained perception pipeline.");
    setText("route", `Route: ${result.route || "—"}`);
    setText("questionType", `Question type: ${result.question_type || "—"}`);

  } catch (err) {
    showError(err.message);
  } finally {
    analyze.disabled = false;
    analyze.querySelector("span:first-child").textContent = "Analyze scene";
  }
});
