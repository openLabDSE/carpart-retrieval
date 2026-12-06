"""Simulated garage conditions for evaluation images (glare, lowlight, clutter, oblique, occlusion, grease).

Moved from the private MANN pilot script so the same degradations can be applied to the type_v2 queries.
Every output is synthetic and evaluation-only. Each function takes a square S x S RGB PIL image on a white
canvas and a ``random.Random`` and returns a degraded image of the same size. One fixed moderate severity.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

S = 512
CONDS = ["glare", "lowlight", "clutter", "oblique", "occlusion", "grease"]


def fit_canvas(im: Image.Image, size: int = S) -> Image.Image:
    """Scale the image to fit a white size x size canvas (up or down), keeping its aspect ratio."""
    im = im.convert("RGB")
    scale = size / max(im.size)
    im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return canvas


def arr(im):
    return np.asarray(im, dtype=np.float32)
def img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
YY, XX = np.mgrid[0:S, 0:S].astype(np.float32)


def blob(cx, cy, sx, sy):
    return np.exp(-(((XX - cx) / sx) ** 2 + ((YY - cy) / sy) ** 2))


def glare(im, rng):
    a = arr(im); m = np.zeros((S, S), np.float32)
    for _ in range(rng.randint(1, 2)):
        m += blob(rng.uniform(.2, .8) * S, rng.uniform(.2, .8) * S, rng.uniform(.06, .12) * S, rng.uniform(.2, .4) * S)
    m = np.clip(m * 1.1, 0, .92)[..., None]
    return img(a * (1 - m) + 255 * m)


def lowlight(im, rng):
    a = arr(im) / 255.0
    a = (a ** 1.5) * rng.uniform(.28, .4)
    a *= np.array([1.0, .93, .82])  # warm dim bulb cast
    a += np.random.default_rng(rng.randint(0, 9999)).normal(0, .03, a.shape)
    return img(a * 255)


def bg_texture(rng):
    g = np.random.default_rng(rng.randint(0, 99999))
    tint = np.array([1.0, .93, .82])  # warm workshop cast
    base = g.uniform(110, 170) * tint
    t = np.ones((S, S, 3), np.float32) * base
    im = img(t); d = ImageDraw.Draw(im)

    def muted(lo, hi):
        v = rng.randint(lo, hi); return tuple(int(np.clip(v * c + rng.randint(-12, 12), 0, 255)) for c in tint)
    for _ in range(35):  # tools, boxes, other objects: muted greys and browns, not bright colours
        x, y = rng.randint(0, S), rng.randint(0, S); w, h = rng.randint(20, 160), rng.randint(10, 120)
        (d.rectangle if rng.random() < .6 else d.ellipse)([x, y, x + w, y + h], fill=muted(40, 190))
    for _ in range(20):
        d.line([rng.randint(0, S), rng.randint(0, S), rng.randint(0, S), rng.randint(0, S)], fill=muted(25, 90), width=rng.randint(2, 7))
    im = im.filter(ImageFilter.GaussianBlur(1.2))
    return arr(im) + g.normal(0, 6, (S, S, 3))


def clutter(im, rng):
    return img(bg_texture(rng) * (arr(im) / 255.0) * 1.35)  # multiply blend: white studio background becomes busy bench


def coeffs(src, dst):
    A = []
    for (x, y), (u, v) in zip(dst, src):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
    B = np.array(src).reshape(8)
    return np.linalg.solve(np.array(A, np.float64), B.astype(np.float64)).tolist()


def oblique(im, rng):
    k = rng.uniform(.22, .34) * S  # one side shrinks: roughly 35-45 degree view
    src = [(0, 0), (S, 0), (S, S), (0, S)]
    dst = [(0, 0), (S, k), (S, S - k), (0, S)] if rng.random() < .5 else [(0, k), (S, 0), (S, S), (0, S - k)]
    out = im.transform((S, S), Image.PERSPECTIVE, coeffs(src, dst), Image.BICUBIC, fillcolor=(225, 225, 225))
    return out


def occlusion(im, rng):
    a = Image.new("L", (S, S), 0); d = ImageDraw.Draw(a)
    side = rng.choice(["l", "r", "b"])
    if side == "l": d.ellipse([-.25 * S, rng.uniform(.25, .55) * S, .25 * S, rng.uniform(.7, 1.0) * S], fill=255)
    elif side == "r": d.ellipse([.75 * S, rng.uniform(.25, .55) * S, 1.25 * S, rng.uniform(.7, 1.0) * S], fill=255)
    else: d.ellipse([rng.uniform(.2, .45) * S, .78 * S, rng.uniform(.6, .85) * S, 1.25 * S], fill=255)
    a = a.filter(ImageFilter.GaussianBlur(6))
    skin = Image.new("RGB", (S, S), (rng.randint(150, 205), rng.randint(105, 150), rng.randint(80, 120)))
    return Image.composite(skin, im, a)


def grease(im, rng):
    a = arr(im) * np.array([.9, .85, .72])  # dirt tint
    m = np.zeros((S, S), np.float32)
    for _ in range(rng.randint(5, 9)):
        m += blob(rng.uniform(0, S), rng.uniform(0, S), rng.uniform(.03, .1) * S, rng.uniform(.03, .1) * S)
    m = np.clip(m * .9, 0, .75)[..., None]
    smudge = np.array([30, 22, 14], np.float32)
    return img(a * (1 - m) + smudge * m)


FN = {"glare": glare, "lowlight": lowlight, "clutter": clutter, "oblique": oblique, "occlusion": occlusion, "grease": grease}
