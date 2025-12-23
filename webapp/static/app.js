const imageInput = document.getElementById("imageInput");
const dropZone = document.getElementById("dropZone");
const originalImg = document.getElementById("originalImage");
const processedImg = document.getElementById("processedImage");
const originalPlaceholder = document.getElementById("originalPlaceholder");
const processedPlaceholder = document.getElementById("processedPlaceholder");
const statusEl = document.getElementById("status");
const strengthInput = document.getElementById("strength");
const strengthValue = document.getElementById("strengthValue");
const resetBtn = document.getElementById("resetBtn");
const downloadBtn = document.getElementById("downloadBtn");
const filterButtons = document.querySelectorAll("[data-filter]");

let currentFile = null;
let originalDataUrl = "";
let lastProcessedDataUrl = "";
let lastFilter = "original";

function setStatus(message, type = "") {
  statusEl.textContent = message;
  statusEl.classList.remove("ok", "error");
  if (type) {
    statusEl.classList.add(type);
  }
}

function showImage(imgEl, placeholderEl, dataUrl) {
  imgEl.src = dataUrl;
  imgEl.classList.add("visible");
  placeholderEl.style.display = "none";
}

function clearImage(imgEl, placeholderEl, message) {
  imgEl.src = "";
  imgEl.classList.remove("visible");
  placeholderEl.style.display = "block";
  if (message) {
    placeholderEl.textContent = message;
  }
}

function setActiveButton(filterName) {
  filterButtons.forEach((btn) => {
    if (btn.dataset.filter === filterName) {
      btn.classList.add("active");
    } else {
      btn.classList.remove("active");
    }
  });
}

function loadFile(file) {
  currentFile = file;
  const reader = new FileReader();
  reader.onload = (event) => {
    originalDataUrl = event.target.result;
    lastProcessedDataUrl = originalDataUrl;
    showImage(originalImg, originalPlaceholder, originalDataUrl);
    showImage(processedImg, processedPlaceholder, originalDataUrl);
    setStatus("Image loaded. Choose a filter.", "ok");
    setActiveButton("original");
    lastFilter = "original";
  };
  reader.readAsDataURL(file);
}

function applyFilter(filterName) {
  if (!currentFile) {
    setStatus("Upload an image first.", "error");
    return;
  }

  setActiveButton(filterName);
  lastFilter = filterName;

  if (filterName === "original") {
    showImage(processedImg, processedPlaceholder, originalDataUrl);
    lastProcessedDataUrl = originalDataUrl;
    setStatus("Showing original image.", "ok");
    return;
  }

  const formData = new FormData();
  formData.append("image", currentFile);
  formData.append("filter", filterName);
  formData.append("strength", strengthInput.value);

  setStatus("Processing...", "");
  fetch("/api/process", {
    method: "POST",
    body: formData,
  })
    .then((response) => response.json())
    .then((data) => {
      if (data.error) {
        setStatus(data.error, "error");
        return;
      }
      const dataUrl = `data:image/png;base64,${data.image}`;
      lastProcessedDataUrl = dataUrl;
      showImage(processedImg, processedPlaceholder, dataUrl);
      setStatus("Done.", "ok");
    })
    .catch(() => {
      setStatus("Processing failed. Try another image.", "error");
    });
}

function updateStrengthUI() {
  const min = Number(strengthInput.min || 1);
  const max = Number(strengthInput.max || 10);
  const val = Number(strengthInput.value || 5);
  const percent = ((val - min) / (max - min)) * 100;
  strengthInput.style.setProperty("--value", `${percent}%`);
  strengthValue.textContent = String(val);
}

function debounce(fn, wait) {
  let timer;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
}

imageInput.addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (file) {
    loadFile(file);
  }
});

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("drag");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("drag");
  const file = event.dataTransfer.files[0];
  if (file) {
    imageInput.value = "";
    loadFile(file);
  }
});

filterButtons.forEach((btn) => {
  btn.addEventListener("click", () => applyFilter(btn.dataset.filter));
});

const debouncedStrengthApply = debounce(() => {
  if (lastFilter && lastFilter !== "original") {
    applyFilter(lastFilter);
  }
}, 400);

strengthInput.addEventListener("input", () => {
  updateStrengthUI();
  debouncedStrengthApply();
});

resetBtn.addEventListener("click", () => {
  if (!originalDataUrl) {
    setStatus("Upload an image first.", "error");
    return;
  }
  applyFilter("original");
});

downloadBtn.addEventListener("click", () => {
  if (!lastProcessedDataUrl) {
    setStatus("No processed image to download.", "error");
    return;
  }
  const link = document.createElement("a");
  link.href = lastProcessedDataUrl;
  link.download = "dip_result.png";
  link.click();
});

clearImage(originalImg, originalPlaceholder, "No image loaded");
clearImage(processedImg, processedPlaceholder, "Select a filter");
updateStrengthUI();
