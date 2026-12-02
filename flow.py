import numpy as np, sys, os
from PIL import Image
from scipy.ndimage import convolve, uniform_filter, gaussian_filter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = ""
OUT = "out"

def load(path):
    """Load image -> grayscale float in [0,1]."""
    im = Image.open(path)
    a = np.asarray(im).astype(np.float64)
    if a.ndim == 3:
        a = a @ np.array([0.299, 0.587, 0.114])
    a = (a - a.min()) / (a.max() - a.min() + 1e-12) if a.max() > 255 else a / 255.0
    return a

def derivatives(I1, I2):
    """Ix, Iy (averaged over both frames, 3x3 Sobel-like) and It."""
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8.0
    ky = kx.T
    I = 0.5 * (I1 + I2)
    Ix = convolve(I, kx, mode="nearest")
    Iy = convolve(I, ky, mode="nearest")
    It = I2 - I1
    return Ix, Iy, It

def optical_flow(I1, I2, windowSize, tau=0.01, smooth=1.0):
    """Single-scale Lucas-Kanade. windowSize=(w,h). Flow set to 0 where
    smallest eigenvalue of A^T A (windowed structure tensor) < tau."""
    w, h = windowSize
    I1s, I2s = gaussian_filter(I1, smooth), gaussian_filter(I2, smooth)
    Ix, Iy, It = derivatives(I1s, I2s)
    # window SUM via box filter (uniform_filter gives mean -> multiply by w*h)
    S = lambda a: uniform_filter(a, size=(h, w), mode="constant") * (w * h)
    Sxx, Sxy, Syy = S(Ix * Ix), S(Ix * Iy), S(Iy * Iy)
    Sxt, Syt = S(Ix * It), S(Iy * It)
    # smallest eigenvalue of [[Sxx,Sxy],[Sxy,Syy]] (closed form)
    tr, det = Sxx + Syy, Sxx * Syy - Sxy ** 2
    lam_min = tr / 2 - np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    # solve [u v]^T = -(A^T A)^-1 A^T b
    det_safe = np.where(np.abs(det) < 1e-12, 1e-12, det)
    u = -(Syy * Sxt - Sxy * Syt) / det_safe
    v = -(-Sxy * Sxt + Sxx * Syt) / det_safe
    valid = lam_min > tau
    u[~valid], v[~valid] = 0, 0
    return u, v, valid

def horn_schunck(I1, I2, lam=150.0, iters=2000, smooth=1.0):
    """Horn-Schunck for the assignment's energy
        E = sum (Ix u + Iy v + It)^2 + lam * sum (|u(x+1,y)-u|^2 + |u(x,y+1)-u|^2 + same for v)
    Setting dE/du = dE/dv = 0 (each pixel touches 4 neighbours) gives
        (Ix^2 + 4lam) u + Ix Iy v = 4lam*ubar - Ix It   (ubar = mean of 4 neighbours)
    solved by Jacobi iteration."""
    I1s, I2s = gaussian_filter(I1, smooth), gaussian_filter(I2, smooth)
    Ix, Iy, It = derivatives(I1s, I2s)
    nb = np.array([[0, .25, 0], [.25, 0, .25], [0, .25, 0]])
    a = 4.0 * lam
    u = np.zeros_like(I1); v = np.zeros_like(I1)
    for _ in range(iters):
        ub, vb = convolve(u, nb, mode="nearest"), convolve(v, nb, mode="nearest")
        P = (Ix * ub + Iy * vb + It) / (a + Ix ** 2 + Iy ** 2)
        u, v = ub - Ix * P, vb - Iy * P
    return u, v

def quiver(u, v, img, title, fname, step=None, scale=None):
    H, W = u.shape
    step = step or max(1, W // 32)
    ys, xs = np.mgrid[0:H:step, 0:W:step]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img, cmap="gray")
    ax.quiver(xs, ys, u[::step, ::step], -v[::step, ::step], color="r",
              angles="xy", scale_units="xy", scale=scale or 0.5, width=0.004)
    ax.set_title(title, fontsize=9); ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=110); plt.close(fig)

pairs = {
    "SYNTH":    (f"{D}synth/synth_000.pgm", f"{D}synth/synth_001.pgm", [9, 15]),
    "SPHERE":   (f"{D}sphere/sphere.0.ppm", f"{D}sphere/sphere.1.ppm", [15, 21]),
    "CORRIDOR": (f"{D}corridor/bt.000.pgm", f"{D}corridor/bt.001.pgm", [15, 21]),
}


if __name__ == "__main__":
    TAU = 0.01
    LAMS = [150, 0.00231, 0.0005]  # 150 as given; 150/255^2 (=same lambda for [0,255] images); smaller
    for name, (p1, p2, wins) in pairs.items():
        I1, I2 = load(p1), load(p2)
        print(name, I1.shape, "mean|It|=%.4f" % np.abs(I2 - I1).mean())
        for w in wins:
            u, v, valid = optical_flow(I1, I2, (w, w), tau=TAU)
            print(f"  LK {w}x{w}: valid={valid.mean()*100:.1f}%  mean u,v over valid = {u[valid].mean():.3f},{v[valid].mean():.3f}")
            quiver(u, v, I1, f"{name} LK {w}x{w} (tau={TAU})", f"{name}_LK_{w}.png")
        for lam in LAMS:
            u, v = horn_schunck(I1, I2, lam=lam)
            print(f"  HS lam={lam}: mean u,v = {u.mean():.3f},{v.mean():.3f}")
            quiver(u, v, I1, f"{name} Horn-Schunck lambda={lam}", f"{name}_HS_{lam}.png")
