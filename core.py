import os
import time
import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.ndimage import uniform_filter, distance_transform_edt
from skimage.metrics import structural_similarity as ssim

EPS = np.finfo(np.float64).eps
GRID = np.arange(256, dtype=np.float64)

HIST_TYPES = ["1D", "2D_mean", "2D_nlm"]
OBJ_NAMES = ["otsu", "kapur", "renyi", "fuzzy"]


# --- Load citra BSDS500 & ground truth ---

def list_bsds_ids(data_dir, split="test"):
    img_dir = os.path.join(data_dir, "images", split)
    return sorted(
        os.path.splitext(f)[0]
        for f in os.listdir(img_dir)
        if f.lower().endswith(".jpg")
    )


def load_bsds_sample(img_id, data_dir, split="test", max_side=320):
    img_path = os.path.join(data_dir, "images", split, f"{img_id}.jpg")
    gt_path = os.path.join(data_dir, "ground_truth", split, f"{img_id}.mat")

    img_rgb = Image.open(img_path).convert("RGB")
    w, h = img_rgb.size
    if h >= w:
        new_h = max_side
        new_w = round(w / h * max_side)
    else:
        new_w = max_side
        new_h = round(h / w * max_side)

    img_resized = img_rgb.resize((new_w, new_h), Image.BICUBIC)
    arr = np.array(img_resized, dtype=np.float64)

    # konversi RGB ke grayscale (ITU-R BT.601)
    gray = 0.2989 * arr[:, :, 0] + 0.5870 * arr[:, :, 1] + 0.1140 * arr[:, :, 2]
    gray_u8 = np.round(gray).clip(0, 255).astype(np.uint8)

    # load semua human ground truth dan resize nearest (seg_measure1.m)
    mat = loadmat(gt_path)
    gt_cell = mat["groundTruth"]
    gt_list = []
    for k in range(gt_cell.shape[1]):
        seg = gt_cell[0, k]["Segmentation"][0, 0]
        seg_rs = np.array(
            Image.fromarray(seg.astype(np.int32)).resize((new_w, new_h), Image.NEAREST),
            dtype=int,
        )
        gt_list.append(seg_rs)

    return np.array(img_resized), gray_u8, gt_list


# --- 3 Representasi Histogram (1D, 2D Local Mean, 2D NLM) ---

def local_mean_filter(gray_u8, size=3):
    # rata-rata tetangga internal 3x3 (Ben Ishak, 2017)
    img = gray_u8.astype(np.float64)
    num = uniform_filter(img, size=size, mode="constant", cval=0.0)
    den = uniform_filter(np.ones_like(img), size=size, mode="constant", cval=0.0)
    return np.round(num / den).clip(0, 255).astype(np.uint8)


def nlmeans_filter(gray_u8, t=7, f=2, sigma=0.2):
    # non-local means sesuai nlmeans.m (Mittal & Saraswat, 2018)
    img = gray_u8.astype(np.float64) / 255.0
    M, N = img.shape
    W = f
    h = 2.08 * sigma

    padded = np.pad(img, W + t, mode="symmetric")
    base = padded[t : t + M + 2 * W, t : t + N + 2 * W]

    sig_est = np.zeros((M, N), dtype=np.float64)
    w_accum = np.zeros((M, N), dtype=np.float64)

    for dy in range(-t, t + 1):
        for dx in range(-t, t + 1):
            shifted = padded[t + dy : t + dy + M + 2 * W, t + dx : t + dx + N + 2 * W]
            if dy == 0 and dx == 0:
                w = 0.01
            else:
                diff2 = (base - shifted) ** 2
                mean_diff2 = uniform_filter(diff2, size=2 * W + 1)[W:-W, W:-W]
                r = np.sqrt(np.maximum(mean_diff2, 0.0))
                w = np.where(r < h, (1.0 - (r / h) ** 2) ** 8, 0.0)

            sig_est += w * shifted[W:-W, W:-W]
            w_accum += w

    out = sig_est / np.maximum(w_accum, 1e-20)
    # pertahankan skala intensitas asli [0, 255] agar sejajar di diagonal histogram 2D
    return np.round(out * 255.0).clip(0, 255).astype(np.uint8)


def build_histograms(gray_u8):
    P1d = np.bincount(gray_u8.ravel(), minlength=256).astype(np.float64) / gray_u8.size

    mean_u8 = local_mean_filter(gray_u8, size=3)
    f_mean = np.zeros((256, 256), dtype=np.float64)
    np.add.at(f_mean, (gray_u8, mean_u8), 1.0)
    P2d_mean = f_mean / gray_u8.size

    nlm_u8 = nlmeans_filter(gray_u8, t=7, f=2, sigma=0.2)
    f_nlm = np.zeros((256, 256), dtype=np.float64)
    np.add.at(f_nlm, (gray_u8, nlm_u8), 1.0)
    P2d_nlm = f_nlm / gray_u8.size

    return {
        "1D": P1d,
        "2D_mean": P2d_mean,
        "2D_nlm": P2d_nlm,
        "mean_u8": mean_u8,
        "nlm_u8": nlm_u8,
    }


# --- 4 Fungsi Objektif (otomatis mendeteksi P 1D atau 2D) ---

def _integral_1d(a):
    s = np.zeros(len(a) + 1, dtype=np.float64)
    s[1:] = np.cumsum(a)
    return s


def _integral_2d(A):
    S = np.zeros((A.shape[0] + 1, A.shape[1] + 1), dtype=np.float64)
    S[1:, 1:] = np.cumsum(np.cumsum(A, axis=0), axis=1)
    return S


def _box_sum(S, r0, r1, c0, c1):
    return np.maximum(S[r1, c1] - S[r0, c1] - S[r1, c0] + S[r0, c0], 0.0)


def _trapmf_batch(X):
    # keanggotaan trapesium batch sesuai fuzzyEntropy.m (Sarkar & Paul, 2014)
    N, D = X.shape
    pts = np.empty((N, D + 4), dtype=np.float64)
    pts[:, :2] = 0.0
    pts[:, 2:-2] = X
    pts[:, -2:] = 255.0

    a = pts[:, 0:-3:2, None]
    b = pts[:, 1:-2:2, None]
    c = pts[:, 2:-1:2, None]
    d = pts[:, 3::2, None]
    g = GRID[None, None, :]

    rise = np.where(b > a, (g - a) / np.where(b > a, b - a, 1.0), (g >= b).astype(np.float64))
    fall = np.where(d > c, (d - g) / np.where(d > c, d - c, 1.0), (g <= c).astype(np.float64))
    return np.clip(np.minimum(rise, fall), 0.0, 1.0)


def _bounds_1d(X):
    idx = np.sort(np.round(X).astype(int), axis=1).clip(0, 255)
    b = np.empty((X.shape[0], X.shape[1] + 2), dtype=int)
    b[:, 0] = 0
    b[:, 1:-1] = idx
    b[:, -1] = 256
    return b[:, :-1], b[:, 1:]


def _bounds_2d(X):
    d = X.shape[1] // 2
    s = np.sort(np.round(X[:, :d]).astype(int), axis=1).clip(0, 255)
    t = np.sort(np.round(X[:, d:]).astype(int), axis=1).clip(0, 255)
    sb = np.empty((X.shape[0], d + 2), dtype=int)
    tb = np.empty((X.shape[0], d + 2), dtype=int)
    sb[:, 0] = tb[:, 0] = 0
    sb[:, 1:-1], tb[:, 1:-1] = s, t
    sb[:, -1] = tb[:, -1] = 256
    return sb[:, :-1], sb[:, 1:], tb[:, :-1], tb[:, 1:]


def make_objective(obj_name, P, alpha=0.5):
    if P.ndim not in (1, 2):
        raise ValueError(f"Histogram harus 1D atau 2D, diterima ndim={P.ndim}")
    is_1d = (P.ndim == 1)

    # 1. Otsu (Liao et al., 2001 untuk 1D; Liu & Li, 1993 / Gong et al., 1998 untuk 2D diagonal)
    if obj_name == "otsu":
        if is_1d:
            int_P = _integral_1d(P)
            int_iP = _integral_1d(GRID * P)
            mu_T = int_iP[256]

            def fit(X):
                b0, b1 = _bounds_1d(X)
                w = np.maximum(int_P[b1] - int_P[b0], 0.0)
                m = w > 1e-15
                mu = np.where(m, (int_iP[b1] - int_iP[b0]) / np.where(m, w, 1.0), 0.0)
                return np.sum(np.where(m, w * (mu - mu_T) ** 2, 0.0), axis=1)
            return fit
        else:
            int_P = _integral_2d(P)
            int_iP = _integral_2d(GRID[:, None] * P)
            int_jP = _integral_2d(GRID[None, :] * P)
            mu_Ti, mu_Tj = int_iP[256, 256], int_jP[256, 256]

            def fit(X):
                b0, b1 = _bounds_1d(X)
                w = _box_sum(int_P, b0, b1, b0, b1)
                m = w > 1e-15
                ws = np.where(m, w, 1.0)
                mui = np.where(m, _box_sum(int_iP, b0, b1, b0, b1) / ws, 0.0)
                muj = np.where(m, _box_sum(int_jP, b0, b1, b0, b1) / ws, 0.0)
                return np.sum(np.where(m, w * ((mui - mu_Ti) ** 2 + (muj - mu_Tj) ** 2), 0.0), axis=1)
            return fit

    # 2. Kapur Entropy (Kapur et al., 1985; Yang et al., 2022 untuk 2D)
    if obj_name == "kapur":
        PlogP = np.where(P > 0.0, P * np.log(np.where(P > 0.0, P, 1.0)), 0.0)
        if is_1d:
            int_P = _integral_1d(P)
            int_PlogP = _integral_1d(PlogP)

            def fit(X):
                b0, b1 = _bounds_1d(X)
                w = np.maximum(int_P[b1] - int_P[b0], 0.0)
                m = w > 1e-15
                ws = np.where(m, w, 1.0)
                h = np.where(m, np.log(ws) - (int_PlogP[b1] - int_PlogP[b0]) / ws, 0.0)
                return np.sum(h, axis=1)
            return fit
        else:
            int_P = _integral_2d(P)
            int_PlogP = _integral_2d(PlogP)

            def fit(X):
                r0, r1, c0, c1 = _bounds_2d(X)
                w = _box_sum(int_P, r0, r1, c0, c1)
                m = w > 1e-15
                ws = np.where(m, w, 1.0)
                plogp = int_PlogP[r1, c1] - int_PlogP[r0, c1] - int_PlogP[r1, c0] + int_PlogP[r0, c0]
                h = np.where(m, np.log(ws) - plogp / ws, 0.0)
                return np.sum(h, axis=1)
            return fit

    # 3. Renyi Entropy (Sahoo et al., 1997; Mittal & Saraswat, 2018; Ben Ishak, 2017)
    if obj_name == "renyi":
        coef = 1.0 / (1.0 - alpha)
        if is_1d:
            int_P = _integral_1d(P)
            int_Pa = _integral_1d(np.where(P > 0.0, P ** alpha, 0.0))

            def fit(X):
                b0, b1 = _bounds_1d(X)
                Pk = np.maximum(int_P[b1] - int_P[b0], 0.0)
                Sa = np.maximum(int_Pa[b1] - int_Pa[b0], 0.0)
                m = Pk > 1e-15
                denom = np.where(m, Pk, 1.0) ** alpha
                h = np.where(m, coef * np.log(np.where(m, Sa / denom, 1.0) + EPS), 0.0)
                return np.sum(h, axis=1)
            return fit
        else:
            int_P = _integral_2d(P)
            int_Pa = _integral_2d(np.where(P > 0.0, P ** alpha, 0.0))

            def fit(X):
                r0, r1, c0, c1 = _bounds_2d(X)
                Pk = _box_sum(int_P, r0, r1, c0, c1)
                Sa = _box_sum(int_Pa, r0, r1, c0, c1)
                m = Pk > 1e-15
                denom = np.where(m, Pk, 1.0) ** alpha
                h = np.where(m, coef * np.log(np.where(m, Sa / denom, 1.0) + EPS), 0.0)
                return np.sum(h, axis=1)
            return fit

    # 4. Fuzzy Entropy (Sarkar & Paul, 2014; Cheng et al., 2000 untuk 2D simetris)
    if obj_name == "fuzzy":
        if is_1d:
            def fit(X):
                U = _trapmf_batch(X)
                Q = U * P[None, None, :]
                Pk = np.sum(Q, axis=2, keepdims=True)
                Pn = np.where(Pk > 0.0, Q / np.where(Pk > 0.0, Pk, 1.0), 0.0)
                H = -np.sum(np.where(Pn > 0.0, Pn * np.log(np.where(Pn > 0.0, Pn, 1.0)), 0.0), axis=2)
                return np.sum(H, axis=1)
            return fit
        else:
            P_sym = 0.5 * (P + P.T)
            PlogP = np.where(P > 0.0, P * np.log(np.where(P > 0.0, P, 1.0)), 0.0)

            def fit(X):
                N, D = X.shape
                n_cls = D // 2 + 1
                U = _trapmf_batch(X).reshape(N * n_cls, 256)
                UlogU = np.zeros_like(U)
                sloped = (U > 0.0) & (U < 1.0)
                UlogU[sloped] = U[sloped] * np.log(U[sloped])

                UP = U @ P_sym
                Pk = np.sum(UP * U, axis=1).reshape(N, n_cls)
                t1 = np.sum((U @ PlogP) * U, axis=1).reshape(N, n_cls)
                t23 = (2.0 * np.sum(UP * UlogU, axis=1)).reshape(N, n_cls)
                m = Pk > 1e-15
                Ps = np.where(m, Pk, 1.0)
                H = np.where(m, np.log(Ps) - (t1 + t23) / Ps, 0.0)
                return np.sum(H, axis=1)
            return fit

    raise ValueError(f"Objektif tidak dikenal: {obj_name}")


# --- Optimizer eKGSA (Mittal & Saraswat, 2018) ---

def get_search_config(hist_ndim, obj_name, k_thr):
    if obj_name == "fuzzy":
        return 2 * k_thr, 0.0, 255.0, "full"
    if hist_ndim == 1 or obj_name == "otsu":
        return k_thr, 0.0, 254.0, "full"
    return 2 * k_thr, 0.0, 254.0, "half"


def extract_thresholds(lbest, hist_ndim, obj_name):
    if obj_name == "fuzzy":
        thr = np.round(0.5 * (lbest[0::2] + lbest[1::2])).astype(int)
        return np.sort(thr)
    if hist_ndim == 1 or obj_name == "otsu":
        return np.sort(np.round(lbest).astype(int))
    d = len(lbest) // 2
    return np.sort(np.round(lbest[:d]).astype(int))


def run_ekgsa(fit_fn, k_thr, dim, low=0.0, up=254.0, sort_mode="half",
              N=None, max_iter=1000, G0=100.0, beta=20.0, seed=42):
    rng = np.random.default_rng(seed)
    if N is None:
        N = k_thr * 10   # sesuai maineKGSA.m: k=2->20, k=3->30, k=4->40, k=5->50

    X = np.trunc(rng.uniform(low, up + 1.0, size=(N, dim)))
    V = np.zeros((N, dim), dtype=np.float64)

    Fbest = -np.inf
    Lbest = None
    best_history = np.empty(max_iter, dtype=np.float64)
    idx_arange = np.arange(N)[:, None]

    for it in range(1, max_iter + 1):
        out = (X < low) | (X > up)
        if np.any(out):
            X[out] = np.trunc(rng.uniform(low, up + 1.0, size=int(np.sum(out))))

        if sort_mode == "half":
            half = dim // 2
            X[:, :half] = np.sort(X[:, :half], axis=1)
            X[:, half:] = np.sort(X[:, half:], axis=1)
        else:
            X = np.sort(X, axis=1)

        fitness = np.nan_to_num(fit_fn(X), nan=0.0, posinf=0.0, neginf=0.0)

        best_idx = int(np.argmax(fitness))
        if fitness[best_idx] > Fbest:
            Fbest = float(fitness[best_idx])
            Lbest = X[best_idx].copy()
        best_history[it - 1] = Fbest

        f_max, f_min = fitness.max(), fitness.min()
        if f_max == f_min:
            M = np.ones(N) / N
        else:
            m_val = (fitness - f_min) / (f_max - f_min)
            M = m_val / m_val.sum()

        G = G0 * np.exp(-beta * it / max_iter)
        kbest = int(round(N * 1.0055 * (0.9944 ** (it * 1000.0 / max_iter))))
        kbest = max(1, min(N, kbest))

        elite_idx = np.argsort(M)[::-1][:kbest]

        diff = X[elite_idx][None, :, :] - X[:, None, :]
        dist = np.linalg.norm(diff, axis=2)
        self_mask = (idx_arange == elite_idx[None, :])
        weight = np.where(self_mask, 0.0, M[elite_idx][None, :] / (dist + EPS))
        E = np.sum(rng.random((N, kbest, dim)) * weight[:, :, None] * diff, axis=1)

        a = E * G
        V = np.trunc(rng.random((N, dim)) * V + a)
        X = X + V

    return Fbest, Lbest, best_history


# --- Segmentasi & 12 Metrik Evaluasi (dengan cache per citra) ---

def segment(gray_u8, thresholds):
    thresholds = np.sort(np.asarray(thresholds, dtype=int))
    levels = np.array([0, *thresholds], dtype=np.uint8)
    seg_gray = levels[np.digitize(gray_u8, thresholds, right=False)]
    seg_label = np.digitize(gray_u8, thresholds, right=True) + 1
    return seg_gray, seg_label


_DX = np.array([[3, 0, -3], [10, 0, -10], [3, 0, -3]], dtype=np.float64) / 16.0
_DY = _DX.T


def _conv2d_same(img, kernel):
    # konvolusi 2D mode="same" dari nol (setara conv2 MATLAB)
    kh, kw = kernel.shape
    ph_top, ph_bot = kh // 2, (kh - 1) // 2
    pw_left, pw_right = kw // 2, (kw - 1) // 2
    k_flip = kernel[::-1, ::-1]
    padded = np.pad(img, ((ph_top, ph_bot), (pw_left, pw_right)), mode="constant", constant_values=0.0)
    out = np.zeros_like(img, dtype=np.float64)
    for r in range(kh):
        for c in range(kw):
            if k_flip[r, c] != 0.0:
                out += k_flip[r, c] * padded[r : r + img.shape[0], c : c + img.shape[1]]
    return out


def _lowpassfilter(rows, cols, cutoff=0.45, n=15):
    xr = np.arange(-(cols - 1) / 2, (cols - 1) / 2 + 1) / (cols - 1) if cols % 2 else np.arange(-cols / 2, cols / 2) / cols
    yr = np.arange(-(rows - 1) / 2, (rows - 1) / 2 + 1) / (rows - 1) if rows % 2 else np.arange(-rows / 2, rows / 2) / rows
    x, y = np.meshgrid(xr, yr)
    return np.fft.ifftshift(1.0 / (1.0 + (np.sqrt(x ** 2 + y ** 2) / cutoff) ** (2 * n)))


def _phasecong2(im):
    nscale, norient = 4, 4
    min_wl, mult, sigma_onf, dtheta_sigma, k_noise, eps = 6.0, 2.0, 0.55, 1.2, 2.0, 1e-4
    theta_sigma = np.pi / norient / dtheta_sigma
    rows, cols = im.shape
    img_fft = np.fft.fft2(im)

    xr = np.arange(-(cols - 1) / 2, (cols - 1) / 2 + 1) / (cols - 1) if cols % 2 else np.arange(-cols / 2, cols / 2) / cols
    yr = np.arange(-(rows - 1) / 2, (rows - 1) / 2 + 1) / (rows - 1) if rows % 2 else np.arange(-rows / 2, rows / 2) / rows
    x, y = np.meshgrid(xr, yr)
    radius = np.fft.ifftshift(np.sqrt(x ** 2 + y ** 2))
    theta = np.fft.ifftshift(np.arctan2(-y, x))
    radius[0, 0] = 1.0
    sin_t, cos_t = np.sin(theta), np.cos(theta)

    lp = _lowpassfilter(rows, cols, 0.45, 15)
    log_gabor = []
    for s in range(nscale):
        fo = 1.0 / (min_wl * (mult ** s))
        lg = np.exp(-((np.log(radius / fo)) ** 2) / (2.0 * (np.log(sigma_onf) ** 2))) * lp
        lg[0, 0] = 0.0
        log_gabor.append(lg)

    energy_all = np.zeros((rows, cols), dtype=np.float64)
    an_all = np.zeros((rows, cols), dtype=np.float64)

    for o in range(norient):
        angl = o * np.pi / norient
        ds = sin_t * np.cos(angl) - cos_t * np.sin(angl)
        dc = cos_t * np.cos(angl) + sin_t * np.sin(angl)
        spread = np.exp(-(np.abs(np.arctan2(ds, dc)) ** 2) / (2.0 * theta_sigma ** 2))

        sum_e = np.zeros((rows, cols), dtype=np.float64)
        sum_o = np.zeros((rows, cols), dtype=np.float64)
        sum_an = np.zeros((rows, cols), dtype=np.float64)
        eo_list, ifft_filts = [], []
        em_n = 0.0

        for s in range(nscale):
            filt = log_gabor[s] * spread
            ifft_filts.append(np.real(np.fft.ifft2(filt)) * np.sqrt(rows * cols))
            eo = np.fft.ifft2(img_fft * filt)
            eo_list.append(eo)
            sum_an += np.abs(eo)
            sum_e += np.real(eo)
            sum_o += np.imag(eo)
            if s == 0:
                em_n = np.sum(filt ** 2)

        x_en = np.sqrt(sum_e ** 2 + sum_o ** 2) + eps
        mean_e, mean_o = sum_e / x_en, sum_o / x_en

        energy = np.zeros((rows, cols), dtype=np.float64)
        for eo in eo_list:
            re, im_o = np.real(eo), np.imag(eo)
            energy += re * mean_e + im_o * mean_o - np.abs(re * mean_o - im_o * mean_e)

        median_e2n = np.median(np.abs(eo_list[0]) ** 2)
        noise_power = (-median_e2n / np.log(0.5)) / em_n
        est_an2 = sum(np.sum(f ** 2) for f in ifft_filts)
        est_aiaj = sum(np.sum(ifft_filts[i] * ifft_filts[j]) for i in range(nscale - 1) for j in range(i + 1, nscale))
        tau = np.sqrt((2.0 * noise_power * est_an2 + 4.0 * noise_power * est_aiaj) / 2.0)
        t_th = (tau * np.sqrt(np.pi / 2.0) + k_noise * np.sqrt((2.0 - np.pi / 2.0) * tau ** 2)) / 1.7

        energy_all += np.maximum(energy - t_th, 0.0)
        an_all += sum_an

    return energy_all / np.maximum(an_all, eps)


def _fsim_features(img_u8):
    y = img_u8.astype(np.float64)
    F = max(1, int(round(min(y.shape) / 256.0)))
    if F > 1:
        k_avg = np.ones((F, F), dtype=np.float64) / (F * F)
        y = _conv2d_same(y, k_avg)[::F, ::F]
    pc = _phasecong2(y)
    g = np.sqrt(_conv2d_same(y, _DX) ** 2 + _conv2d_same(y, _DY) ** 2)
    return pc, g


def prepare_fsim_ref(ref_u8):
    # hitung pc1 & g1 citra referensi sekali saja per citra
    return _fsim_features(ref_u8)


def compute_fsim(ref_u8, seg_u8, ref_cache=None):
    pc1, g1 = ref_cache if ref_cache is not None else _fsim_features(ref_u8)
    pc2, g2 = _fsim_features(seg_u8)
    pc_sim = (2.0 * pc1 * pc2 + 0.85) / (pc1 ** 2 + pc2 ** 2 + 0.85)
    g_sim = (2.0 * g1 * g2 + 160.0) / (g1 ** 2 + g2 ** 2 + 160.0)
    pcm = np.maximum(pc1, pc2)
    return float(np.sum(g_sim * pc_sim * pcm) / np.maximum(np.sum(pcm), EPS))


def eval_pixel_metrics(ref_u8, seg_u8, fsim_ref=None):
    ref = ref_u8.astype(np.float64)
    seg = seg_u8.astype(np.float64)
    err = ref - seg
    mse = float(np.mean(err ** 2))
    ref_sq = float(np.sum(ref * ref))
    ref_sum = float(np.sum(ref))

    return {
        "SSIM": float(ssim(ref_u8, seg_u8, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)),
        "FSIM": compute_fsim(ref_u8, seg_u8, ref_cache=fsim_ref),
        "RMSE": float(np.sqrt(mse)),
        "PSNR": float(10.0 * np.log10((255.0 ** 2) / mse)) if mse > 0 else 99.0,
        "NCC": float(np.sum(ref * seg) / ref_sq) if ref_sq > 0 else 0.0,
        "AD": float(np.mean(err)),
        "MD": float(np.max(err)),
        "NAE": float(np.sum(np.abs(err)) / ref_sum) if ref_sum > 0 else 0.0,
    }


def _boundary_map(lbl):
    if np.all(lbl == lbl.flat[0]):
        b = np.zeros_like(lbl, dtype=bool)
        b[0, :] = b[-1, :] = b[:, 0] = b[:, -1] = True
        return b
    gy, gx = np.gradient(lbl.astype(np.float64))
    return (np.abs(gx) + np.abs(gy)) > 0


def prepare_gt_cache(gt_list):
    # precompute batas dan distance transform ground truth sekali saja per citra
    cache = []
    for gt in gt_list:
        l2 = gt.astype(int) - int(gt.min())
        b2 = _boundary_map(gt)
        edt_b2 = distance_transform_edt(~b2)
        cache.append((l2, b2, edt_b2))
    return cache


def eval_against_gt(seg_label, gt_list, gt_cache=None):
    if gt_cache is None:
        gt_cache = prepare_gt_cache(gt_list)

    l1 = seg_label.astype(int) - int(seg_label.min())
    b1 = _boundary_map(seg_label)
    edt_b1 = distance_transform_edt(~b1)
    n_l1 = int(l1.max()) + 1

    bde_s, pri_s, voi_s, gce_s = [], [], [], []
    for l2, b2, edt_b2 in gt_cache:
        n = np.zeros((n_l1, int(l2.max()) + 1), dtype=np.float64)
        np.add.at(n, (l1, l2), 1.0)

        N = n.sum()
        n_u = n.sum(axis=1)
        n_v = n.sum(axis=0)

        pri = 1.0 - (np.sum(n_u ** 2) / 2.0 + np.sum(n_v ** 2) / 2.0 - np.sum(n ** 2)) / (N * (N - 1.0) / 2.0)

        e1 = 1.0 - np.sum(np.sum(n ** 2, axis=1) / np.where(n_u == 0, 1.0, n_u)) / N
        e2 = 1.0 - np.sum(np.sum(n ** 2, axis=0) / np.where(n_v == 0, 1.0, n_v)) / N
        gce = min(e1, e2)

        joint = n / N
        m1 = joint.sum(axis=1, keepdims=True)
        m2 = joint.sum(axis=0, keepdims=True)
        h1 = -np.sum(m1[m1 > 0] * np.log2(m1[m1 > 0]))
        h2 = -np.sum(m2[m2 > 0] * np.log2(m2[m2 > 0]))
        prod = m1 * m2
        mask = (joint > 0) & (prod > 0)
        mi = np.sum(joint[mask] * np.log2(joint[mask] / prod[mask]))
        voi = h1 + h2 - 2.0 * mi

        bde = 0.5 * (edt_b2[b1].mean() + edt_b1[b2].mean())

        bde_s.append(bde)
        pri_s.append(pri)
        voi_s.append(voi)
        gce_s.append(gce)

    return {
        "BDE": float(np.mean(bde_s)),
        "PRI": float(np.mean(pri_s)),
        "VoI": float(np.mean(voi_s)),
        "GCE": float(np.mean(gce_s)),
    }


def run_single_image(img_id, data_dir, split="test", k_list=(2, 3, 4, 5),
                     n_runs=10, max_iter=1000, alpha=0.5, base_seed=42):
    _, gray_u8, gt_list = load_bsds_sample(img_id, data_dir=data_dir, split=split)

    t0 = time.time()
    hists = build_histograms(gray_u8)
    hist_time = time.time() - t0

    # cache fitur referensi FSIM & peta jarak GT sekali per citra
    fsim_ref = prepare_fsim_ref(gray_u8)
    gt_cache = prepare_gt_cache(gt_list)

    # precompute fungsi objektif untuk seluruh 12 kombinasi sekali per citra
    objectives = {
        (ht, obj): make_objective(obj, hists[ht], alpha=alpha)
        for ht in HIST_TYPES
        for obj in OBJ_NAMES
    }

    rows = []
    for k_thr in k_list:
        level = k_thr + 1
        for ht in HIST_TYPES:
            hist_ndim = hists[ht].ndim
            for obj in OBJ_NAMES:
                fit_fn = objectives[(ht, obj)]
                dim, low, up, sort_mode = get_search_config(hist_ndim, obj, k_thr)

                for run_idx in range(n_runs):
                    seed = base_seed + run_idx
                    t_opt = time.time()
                    fbest, lbest, _ = run_ekgsa(
                        fit_fn, k_thr=k_thr, dim=dim, low=low, up=up,
                        sort_mode=sort_mode, max_iter=max_iter, seed=seed
                    )
                    opt_time = time.time() - t_opt

                    thr = extract_thresholds(lbest, hist_ndim, obj)
                    seg_gray, seg_label = segment(gray_u8, thr)

                    m_pix = eval_pixel_metrics(gray_u8, seg_gray, fsim_ref=fsim_ref)
                    m_lbl = eval_against_gt(seg_label, gt_list, gt_cache=gt_cache)

                    rows.append({
                        "image": img_id,
                        "k": k_thr,
                        "level": level,
                        "run": run_idx + 1,
                        "seed": seed,
                        "hist": ht,
                        "objective": obj,
                        "method": f"{ht}-{obj}",
                        "fitness": fbest,
                        "thresholds": ",".join(map(str, thr.tolist())),
                        "hist_time_s": hist_time,
                        "opt_time_s": opt_time,
                        **m_lbl,
                        **m_pix,
                    })

    return rows
