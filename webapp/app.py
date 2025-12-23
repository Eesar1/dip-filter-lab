from flask import Flask, render_template, request, jsonify
import base64
import numpy as np
import cv2

app = Flask(__name__)


def decode_image(file_storage):
    data = np.frombuffer(file_storage.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Unsupported or corrupted image.")
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def to_gray(img):
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def ensure_bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def normalize_uint8(img):
    if img.dtype == np.uint8:
        return img
    img = img.astype(np.float32)
    minv = float(np.min(img))
    maxv = float(np.max(img))
    if maxv - minv < 1e-6:
        return np.zeros(img.shape, dtype=np.uint8)
    img = (img - minv) / (maxv - minv)
    return (img * 255.0).astype(np.uint8)


def encode_png(img):
    img8 = normalize_uint8(img)
    ok, buf = cv2.imencode(".png", img8)
    if not ok:
        raise ValueError("Failed to encode image.")
    return base64.b64encode(buf).decode("ascii")


def clamp_kernel(k, shape):
    max_k = min(shape)
    if max_k % 2 == 0:
        max_k -= 1
    if max_k < 3:
        return 3
    return min(k, max_k)


def strength_to_kernel(strength, max_k=11, shape=None):
    strength = int(np.clip(strength, 1, 10))
    k = 2 * strength + 1
    k = int(min(k, max_k))
    if shape is not None:
        k = clamp_kernel(k, shape)
    return k


def strength_to_cutoff(strength, shape):
    strength = int(np.clip(strength, 1, 10))
    min_dim = min(shape)
    return max(2, int(min_dim * (0.05 + strength * 0.03)))


def freq_distance(shape):
    rows, cols = shape
    u = np.arange(cols) - cols // 2
    v = np.arange(rows) - rows // 2
    U, V = np.meshgrid(u, v)
    return np.sqrt(U ** 2 + V ** 2)


def apply_freq_filter(img, mask):
    gray = to_gray(img).astype(np.float32)
    fshift = np.fft.fftshift(np.fft.fft2(gray))
    filtered = fshift * mask
    inv = np.fft.ifft2(np.fft.ifftshift(filtered))
    return normalize_uint8(np.abs(inv))


def wiener_filter(img, ksize):
    gray = to_gray(img).astype(np.float32)
    ksize = clamp_kernel(ksize, gray.shape)
    mean = cv2.blur(gray, (ksize, ksize))
    mean_sq = cv2.blur(gray * gray, (ksize, ksize))
    var = mean_sq - mean * mean
    noise = np.mean(var)
    result = mean + (np.maximum(var - noise, 0) / (var + 1e-8)) * (gray - mean)
    return normalize_uint8(result)


def remove_small(mask, min_area):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            out[labels == i] = 255
    return out


def fill_holes(mask):
    h, w = mask.shape
    flood = mask.copy()
    mask_ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, mask_ff, (0, 0), 255)
    flood_inv = cv2.bitwise_not(flood)
    return cv2.bitwise_or(mask, flood_inv)


def mask_otsu(img):
    gray = to_gray(img)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


def mask_kmeans(img, k=3):
    gray = to_gray(img)
    Z = gray.reshape((-1, 1)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    _, labels, centers = cv2.kmeans(Z, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    centers = centers.flatten()
    tumor_cluster = int(np.argmax(centers))
    mask = (labels.flatten() == tumor_cluster).reshape(gray.shape)
    return (mask.astype(np.uint8) * 255)


def clean_mask(mask, strength):
    k_small = strength_to_kernel(strength, max_k=7, shape=mask.shape)
    k_large = min(k_small + 2, 9)
    se_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_small, k_small))
    se_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_large, k_large))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se_small)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, se_large)
    mask = remove_small(mask, min_area=80)
    mask = fill_holes(mask)
    return mask


def overlay_red(base_img, mask, alpha=0.55):
    base = ensure_bgr(base_img).copy()
    overlay = base.copy()
    overlay[mask > 0] = (0, 0, 255)
    blended = cv2.addWeighted(base, 1 - alpha, overlay, alpha, 0)
    return blended


def blend_intensity(original, processed, strength):
    alpha = float(np.clip(strength, 1, 10) - 1) / 9.0
    base = ensure_bgr(original)
    out = ensure_bgr(processed)
    if base.shape[:2] != out.shape[:2]:
        out = cv2.resize(out, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_LINEAR)
    base = normalize_uint8(base)
    out = normalize_uint8(out)
    return cv2.addWeighted(base, 1 - alpha, out, alpha, 0)


def full_pipeline(img, strength):
    gray = to_gray(img)
    eq = cv2.equalizeHist(gray)
    k = strength_to_kernel(strength, max_k=9, shape=gray.shape)
    med = cv2.medianBlur(eq, k)
    avg = cv2.blur(med, (k, k))

    cutoff = strength_to_cutoff(strength, gray.shape)
    D = freq_distance(gray.shape)
    sigma = max(2.0, cutoff / 2.0)
    H = np.exp(-(D ** 2) / (2 * sigma ** 2))
    freq_smoothed = apply_freq_filter(avg, H)

    restored = wiener_filter(freq_smoothed, k)
    otsu = mask_otsu(restored)
    kmeans = mask_kmeans(restored, k=3)
    mask = clean_mask(cv2.bitwise_and(otsu, kmeans), strength)

    return overlay_red(img, mask)


def process_image(img, filter_name, strength):
    strength = int(strength)
    if filter_name == "original":
        return ensure_bgr(img)
    result = None
    if filter_name == "hist_eq":
        g = to_gray(img)
        clip = 1.0 + (strength * 0.4)
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        result = clahe.apply(g)
    elif filter_name == "median":
        g = to_gray(img)
        k = strength_to_kernel(strength, max_k=11, shape=g.shape)
        result = cv2.medianBlur(g, k)
    elif filter_name == "average":
        g = to_gray(img)
        k = strength_to_kernel(strength, max_k=15, shape=g.shape)
        result = cv2.blur(g, (k, k))
    elif filter_name == "sobel":
        g = to_gray(img).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy) * (0.6 + strength / 10.0)
        result = normalize_uint8(mag)
    elif filter_name == "prewitt":
        g = to_gray(img).astype(np.float32)
        kx = np.array([[1, 0, -1],
                       [1, 0, -1],
                       [1, 0, -1]], dtype=np.float32)
        ky = np.array([[1, 1, 1],
                       [0, 0, 0],
                       [-1, -1, -1]], dtype=np.float32)
        gx = cv2.filter2D(g, cv2.CV_32F, kx)
        gy = cv2.filter2D(g, cv2.CV_32F, ky)
        mag = cv2.magnitude(gx, gy) * (0.6 + strength / 10.0)
        result = normalize_uint8(mag)
    elif filter_name == "fft_mag":
        g = to_gray(img).astype(np.float32)
        fshift = np.fft.fftshift(np.fft.fft2(g))
        mag = np.log(1 + np.abs(fshift))
        gamma = max(0.5, 1.4 - strength * 0.07)
        mag = np.power(mag, gamma)
        result = normalize_uint8(mag)
    elif filter_name == "fft_phase":
        g = to_gray(img).astype(np.float32)
        fshift = np.fft.fftshift(np.fft.fft2(g))
        phase = np.angle(fshift)
        phase = (phase + np.pi) / (2 * np.pi)
        gamma = max(0.5, 1.4 - strength * 0.07)
        phase = np.power(phase, gamma)
        result = normalize_uint8(phase)
    elif filter_name == "gaussian_lpf":
        g = to_gray(img)
        cutoff = strength_to_cutoff(strength, g.shape)
        sigma = max(2.0, cutoff / 2.0)
        D = freq_distance(g.shape)
        H = np.exp(-(D ** 2) / (2 * sigma ** 2))
        result = apply_freq_filter(g, H)
    elif filter_name == "ideal_hpf":
        g = to_gray(img)
        cutoff = strength_to_cutoff(strength, g.shape)
        D = freq_distance(g.shape)
        H = (D > cutoff).astype(np.float32)
        result = apply_freq_filter(g, H)
    elif filter_name == "butterworth_lpf":
        g = to_gray(img)
        cutoff = strength_to_cutoff(strength, g.shape)
        D = freq_distance(g.shape)
        H = 1.0 / (1.0 + (D / (cutoff + 1e-6)) ** 4)
        result = apply_freq_filter(g, H)
    elif filter_name == "butterworth_hpf":
        g = to_gray(img)
        cutoff = strength_to_cutoff(strength, g.shape)
        D = freq_distance(g.shape)
        H = 1.0 - 1.0 / (1.0 + (D / (cutoff + 1e-6)) ** 4)
        result = apply_freq_filter(g, H)
    elif filter_name == "band_pass":
        g = to_gray(img)
        cutoff = strength_to_cutoff(strength, g.shape)
        low = max(2, int(cutoff * 0.6))
        high = int(cutoff * 1.4)
        D = freq_distance(g.shape)
        H = ((D >= low) & (D <= high)).astype(np.float32)
        result = apply_freq_filter(g, H)
    elif filter_name == "wiener":
        g = to_gray(img)
        k = strength_to_kernel(strength, max_k=9, shape=g.shape)
        result = wiener_filter(g, k)
    elif filter_name == "otsu":
        result = mask_otsu(img)
    elif filter_name == "kmeans":
        result = mask_kmeans(img, k=3)
    elif filter_name == "morphology":
        mask = mask_kmeans(img, k=3)
        result = clean_mask(mask, strength)
    elif filter_name == "pseudocolor":
        g = to_gray(img)
        g8 = normalize_uint8(g)
        result = cv2.applyColorMap(g8, cv2.COLORMAP_TURBO)
    elif filter_name == "overlay":
        otsu = mask_otsu(img)
        kmeans = mask_kmeans(img, k=3)
        mask = clean_mask(cv2.bitwise_and(otsu, kmeans), strength)
        result = overlay_red(img, mask)
    elif filter_name == "pipeline":
        result = full_pipeline(img, strength)
    else:
        raise ValueError("Unknown filter: %s" % filter_name)

    return blend_intensity(img, result, strength)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/process", methods=["POST"])
def api_process():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded."}), 400
    img_file = request.files["image"]
    filter_name = request.form.get("filter", "original")
    strength = request.form.get("strength", 5)

    try:
        img = decode_image(img_file)
        result = process_image(img, filter_name, strength)
        return jsonify({"image": encode_png(result)})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    import os

    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
