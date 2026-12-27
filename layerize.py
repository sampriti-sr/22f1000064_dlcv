#!/usr/bin/env python3
"""
Layered representation from a single image.

Input : one RGB image
Output: depth-ordered stack of RGBA layers, each with
        (a) a semantic group (people / animals / vehicles / furniture / objects / background)
        (b) a depth rank (near -> far recorded in manifest)
        (c) intrinsic split: albedo + shading RGBA per layer (stretch goal)
        plus: recomposite.png, depth.png, parallax.gif, preview.png, manifest.json

Backends
  models    : Mask2Former panoptic (semantic grouping) + Depth Anything V2 (depth)  [needs torch + transformers]
  classical : k-means regions + vertical/luminance depth prior  [no weights; for smoke tests / ablation baseline]

Usage
  python layerize.py photo.jpg -o out --backend models
  python layerize.py images_dir/ -o out --backend classical
"""
import argparse
import json
import os
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

# --------------------------------------------------------------------------- semantic groups
GROUPS = {
    "people": {"person"},
    "animals": {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"},
    "vehicles": {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"},
    "furniture": {"bench", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv",
                  "refrigerator", "oven", "sink", "microwave", "toaster", "clock", "vase"},
}


def label_to_group(label: str) -> str:
    for g, labels in GROUPS.items():
        if label in labels:
            return g
    return "objects"


@dataclass
class Layer:
    name: str
    group: str
    mask: np.ndarray          # bool HxW (visible region, hard partition)
    depth: float = 0.0        # median normalized depth, 1 = nearest


# --------------------------------------------------------------------------- backends
def backend_models(img: Image.Image, seg_model: str, depth_model: str, seg_threshold: float = 0.5):
    """Returns (things, depth). things = list[(label, bool mask)]; depth in [0,1], 1 = near."""
    import torch  # noqa: F401
    from transformers import pipeline

    W, H = img.size
    seg = pipeline("image-segmentation", model=seg_model)
    things = []
    segs = seg(img, subtask="panoptic", threshold=seg_threshold)
    print("  segments:", [(s["label"], round(float(s["score"] or 0), 2)) for s in segs])
    for s in segs:
        label = s["label"]
        # Panoptic "stuff" labels end in -merged/-other or are not COCO things -> treated as stuff.
        if label_to_group(label) == "objects" and not is_coco_thing(label):
            continue
        m = np.array(s["mask"].resize((W, H), Image.NEAREST)) > 127
        things.append((label, m))

    dep = pipeline("depth-estimation", model=depth_model)
    d = np.array(dep(img)["depth"].resize((W, H), Image.BICUBIC)).astype(np.float32)
    d = (d - d.min()) / (d.max() - d.min() + 1e-8)  # Depth Anything: larger = nearer (disparity-like)
    return things, d


COCO_THINGS = set().union(*GROUPS.values()) | {
    "traffic light", "fire hydrant", "stop sign", "parking meter", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog",
    "pizza", "donut", "cake", "mouse", "remote", "keyboard", "cell phone", "book", "scissors",
    "teddy bear", "hair drier", "toothbrush", "mouse", "laptop"}


def is_coco_thing(label):
    return label in COCO_THINGS


def backend_classical(img: Image.Image, k: int = 6):
    """Weight-free baseline: k-means on Lab+xy for regions, depth prior = lower in frame is nearer."""
    rgb = np.array(img)
    H, W = rgb.shape[:2]
    s = 256 / max(H, W)
    small = cv2.resize(rgb, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = small.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    feats = np.dstack([lab, xx[..., None] * 0.5, yy[..., None] * 0.5]).reshape(-1, 5)
    cv2.setRNGSeed(0)
    _, lbl, _ = cv2.kmeans(feats, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5),
                           3, cv2.KMEANS_PP_CENTERS)
    lbl = cv2.resize(lbl.reshape(h, w).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    things = [(f"region_{i}", lbl == i) for i in range(k)]
    yprior = np.linspace(0, 1, H, dtype=np.float32)[:, None].repeat(W, 1)
    lum = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, (0, 0), 25)
    depth = 0.8 * yprior + 0.2 * (1 - lum)
    return things, (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)


# --------------------------------------------------------------------------- layer construction
def build_layers(things, depth, max_layers=8, stuff_planes=2, min_area=0.004):
    H, W = depth.shape
    area = H * W
    things = [(l, m) for l, m in things if m.sum() >= min_area * area]
    things.sort(key=lambda t: -t[1].sum())
    keep = things[: max(1, max_layers - stuff_planes)]
    layers = []
    covered = np.zeros((H, W), bool)
    for label, m in keep:
        m = m & ~covered                      # enforce hard partition
        covered |= m
        layers.append(Layer(f"{label}_{len(layers)}", label_to_group(label) if is_coco_thing(label) else "objects", m))

    stuff = ~covered
    if stuff.sum() > 0:
        k = max(1, stuff_planes)
        edges = np.quantile(depth[stuff], np.linspace(0, 1, k + 1))
        for i in range(k):
            hi = depth <= edges[i + 1] if i == k - 1 else depth < edges[i + 1]
            m = stuff & (depth >= edges[i]) & hi
            if m.sum() > 0:
                nm = "background" if k == 1 else f"background_plane{i}"
                layers.append(Layer(nm, "background", m))

    for L in layers:
        L.depth = float(np.median(depth[L.mask]))
    layers.sort(key=lambda L: L.depth)         # index 0 = farthest (bottom of stack)
    return layers


def inpaint_bottom(rgb, hole):
    """Fill pixels hidden behind nearer layers so the bottom layer is complete (enables parallax)."""
    H, W = hole.shape
    hole = cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8))
    s = min(1.0, 512 / max(H, W))
    sm = cv2.resize(rgb, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    hm = cv2.resize(hole, (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_NEAREST)
    filled = cv2.inpaint(sm, hm, 5, cv2.INPAINT_TELEA)
    filled = cv2.resize(filled, (W, H), interpolation=cv2.INTER_CUBIC)
    out = rgb.copy()
    out[hole > 0] = filled[hole > 0]
    return out


def soft_alpha(mask, sigma=0.8):
    a = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    return np.clip(np.maximum(a, mask.astype(np.float32)), 0, 1)


# --------------------------------------------------------------------------- intrinsic decomposition
def intrinsic(rgb_u8, iters=3):
    """Classical Retinex-style split: shading = edge-preserving-smoothed luminance, albedo = rgb / shading.
    Swap with a learned model (e.g. Marigold-IID) for the stretch goal."""
    rgb = rgb_u8.astype(np.float32) / 255
    H, W = rgb.shape[:2]
    s = min(1.0, 1024 / max(H, W))
    sm = cv2.resize(rgb, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    lum = sm.mean(2).astype(np.float32)
    shade = lum.copy()
    for _ in range(iters):
        shade = cv2.bilateralFilter(shade, 9, 0.12, 12)
    shade = cv2.resize(np.maximum(shade, 0.03), (W, H), interpolation=cv2.INTER_LINEAR)
    alb = rgb / shade[..., None]
    alb = np.clip(alb / (np.percentile(alb, 99) + 1e-6), 0, 1)
    shd = np.clip(shade / (shade.max() + 1e-6), 0, 1)
    return (alb * 255).astype(np.uint8), (np.repeat(shd[..., None], 3, 2) * 255).astype(np.uint8)


# --------------------------------------------------------------------------- composite / demo
def over(dst, src_rgb, src_a):
    return src_rgb * src_a[..., None] + dst * (1 - src_a[..., None])


def composite(rgbs, alphas):
    out = np.zeros_like(rgbs[0], dtype=np.float32)
    for c, a in zip(rgbs, alphas):
        out = over(out, c.astype(np.float32), a)
    return out


def parallax_gif(rgbs, alphas, depths, path, frames=24, amp=0.02):
    H, W = alphas[0].shape
    d = np.array(depths)
    dn = (d - d.min()) / (d.max() - d.min() + 1e-8)
    imgs = []
    for t in range(frames):
        dx = amp * W * np.sin(2 * np.pi * t / frames)
        out = np.zeros((H, W, 3), np.float32)
        for c, a, z in zip(rgbs, alphas, dn):
            M = np.float32([[1, 0, dx * z], [0, 1, 0]])
            c2 = cv2.warpAffine(c.astype(np.float32) * a[..., None], M, (W, H), borderMode=cv2.BORDER_REPLICATE)
            a2 = cv2.warpAffine(a, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
            out = c2 + out * (1 - a2[..., None])
        imgs.append(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)))
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=60, loop=0)


def checker(h, w, s=16):
    yy, xx = np.indices((h, w))
    g = (((yy // s) + (xx // s)) % 2) * 40 + 170
    return np.repeat(g[..., None], 3, 2).astype(np.float32)


def preview_sheet(rgbs, alphas, names, path, thumb=256):
    tiles = []
    for c, a, n in zip(rgbs, alphas, names):
        h, w = a.shape
        s = thumb / max(h, w)
        sz = (int(w * s), int(h * s))
        cs, as_ = cv2.resize(c, sz), cv2.resize(a, sz)
        t = over(checker(sz[1], sz[0]), cs.astype(np.float32), as_).astype(np.uint8)
        t = cv2.copyMakeBorder(t, 0, 20, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(t, n[:28], (3, t.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        tile = np.full((thumb + 20, thumb, 3), 255, np.uint8)
        tile[: t.shape[0], : t.shape[1]] = t
        tiles.append(tile)
    cols = min(4, len(tiles))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    Image.fromarray(np.vstack(rows)).save(path)


# --------------------------------------------------------------------------- main per-image
def process(path, out_root, args):
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(out_root, name)
    os.makedirs(out, exist_ok=True)
    img = Image.open(path).convert("RGB")
    if max(img.size) > args.max_side:
        s = args.max_side / max(img.size)
        img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
    rgb = np.array(img)
    H, W = rgb.shape[:2]

    if args.backend == "models":
        things, depth = backend_models(img, args.seg_model, args.depth_model, args.seg_threshold)
    else:
        things, depth = backend_classical(img)

    layers = build_layers(things, depth, args.max_layers, args.stuff_planes)

    # RGB + alpha per layer (index 0 = bottom / farthest)
    rgbs, alphas = [], []
    for i, L in enumerate(layers):
        if i == 0:
            bottom = inpaint_bottom(rgb, ~L.mask)
            rgbs.append(bottom)
            alphas.append(np.ones((H, W), np.float32))
        else:
            rgbs.append(rgb)
            alphas.append(soft_alpha(L.mask))

    recomp = np.clip(composite(rgbs, alphas), 0, 255).astype(np.uint8)
    mse = np.mean((recomp.astype(np.float32) - rgb.astype(np.float32)) ** 2)
    psnr = float(10 * np.log10(255 ** 2 / max(mse, 1e-8)))

    manifest = {"image": os.path.basename(path), "size": [W, H], "backend": args.backend,
                "recomposite_psnr_db": round(psnr, 2),
                "order": "layer_00 = farthest (bottom); highest index = nearest (top)", "layers": []}
    for i, L in enumerate(layers):
        stem = f"layer_{i:02d}_{L.name}"
        a8 = (alphas[i] * 255).astype(np.uint8)
        Image.fromarray(np.dstack([rgbs[i], a8]), "RGBA").save(os.path.join(out, stem + ".png"))
        entry = {"index": i, "name": L.name, "group": L.group, "median_depth": round(L.depth, 4),
                 "rank_near_to_far": len(layers) - i, "area_frac": round(float(L.mask.mean()), 4),
                 "rgba": stem + ".png"}
        if args.intrinsic:
            alb, shd = intrinsic(rgbs[i])
            Image.fromarray(np.dstack([alb, a8]), "RGBA").save(os.path.join(out, stem + "_albedo.png"))
            Image.fromarray(np.dstack([shd, a8]), "RGBA").save(os.path.join(out, stem + "_shading.png"))
            entry.update(albedo=stem + "_albedo.png", shading=stem + "_shading.png")
        manifest["layers"].append(entry)

    Image.fromarray((depth * 255).astype(np.uint8)).save(os.path.join(out, "depth.png"))
    Image.fromarray(recomp).save(os.path.join(out, "recomposite.png"))
    preview_sheet(rgbs, alphas, [f"{i}:{L.name}" for i, L in enumerate(layers)], os.path.join(out, "preview.png"))
    if not args.no_gif:
        parallax_gif(rgbs, alphas, [L.depth for L in layers], os.path.join(out, "parallax.gif"))
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[{name}] {len(layers)} layers | recomposite PSNR {psnr:.1f} dB | -> {out}")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="image file or directory")
    ap.add_argument("-o", "--out", default="out")
    ap.add_argument("--backend", choices=["models", "classical"], default="models")
    ap.add_argument("--seg-model", default="facebook/mask2former-swin-tiny-coco-panoptic")
    ap.add_argument("--depth-model", default="depth-anything/Depth-Anything-V2-Small-hf")
    ap.add_argument("--seg-threshold", type=float, default=0.5, help="min panoptic segment score (HF default 0.9 drops many objects)")
    ap.add_argument("--max-layers", type=int, default=8)
    ap.add_argument("--stuff-planes", type=int, default=2, help="depth planes for non-object background")
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--no-intrinsic", dest="intrinsic", action="store_false")
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()

    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    paths = ([os.path.join(args.input, f) for f in sorted(os.listdir(args.input)) if f.lower().endswith(exts)]
             if os.path.isdir(args.input) else [args.input])
    for p in paths:
        process(p, args.out, args)


if __name__ == "__main__":
    main()
