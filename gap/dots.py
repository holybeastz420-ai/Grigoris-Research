"""Position evaluators. No ground truth for generated images is assumed."""
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(1)


def inside(z, lo=.2, hi=.8):
    return (z >= lo) & (z <= hi)


def contour(x, threshold=.5):
    """Reconstructed detector on a gray [0,1] frame. Return pixel-index centroid."""
    h = len(x)
    mask = (x > threshold).astype("uint8")
    # cv2 contours include isolated dots. Ignore specks of <=2 lit pixels.
    curves, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for curve in curves:
        u, v, w, d = cv2.boundingRect(curve)
        patch = np.zeros((d, w), np.uint8)
        cv2.drawContours(patch, [curve], 0, 1, cv2.FILLED, offset=(-u, -v))
        ys, xs = np.nonzero(patch & mask[v:v+d, u:u+w])
        if len(xs) >= 3:
            blobs.append((len(xs), xs.mean()+u, ys.mean()+v, w, d))
    size, cx, cy, w, d = max(blobs) if blobs else (0, np.nan, np.nan, 0, 0)
    expected = 21 if h == 64 else 4 * np.pi
    circle = (len(blobs) == 1 and .45 <= size/expected <= 1.7 and 2 <= min(w, d)
              and max(w, d) <= 8 and min(w, d)/max(w, d) >= .5)
    return len(blobs), cx, cy, size, circle


@lru_cache(None)
def reference():
    from source import gen_img_circle
    t = np.asarray(gen_img_circle(5, (2, 2), 2), dtype=np.float32)[:, :, 0] / 255.
    assert t.sum() == 21
    return t


def matching(img):
    """Foreground-normalized squared error (all pixels, all RGB channels)."""
    t = reference()
    gray = img.mean(2)
    cross = cv2.matchTemplate(gray, t, cv2.TM_CCORR)
    y, x = np.unravel_index(np.argmax(cross), cross.shape)
    energy = np.square(img).sum()/3
    err = (energy + 21 - 2 * cross[y, x]) / 21
    return x+2, y+2, max(0., err)


def evaluate(img, threshold=.5, original=None):
    paper = img.shape[1] == 64
    if paper:
        assert img.dtype == np.uint8 and img.shape[1:] == (64, 64, 3)
        scaled = img.astype(np.float32)/255
        gray = scaled.mean(3)
    else:
        assert img.shape[1:] == (16, 16)
        gray = np.clip((img+1)/2, 0, 1)
    df = pd.DataFrame([contour(im, threshold) for im in gray],
                      columns=["pieces", "cx", "cy", "area", "circle"])
    df["peak"] = gray.max((1, 2))
    df["mass"] = gray.sum((1, 2))
    df["z"] = df.cx/63 if paper else (df.cx+.5-3)/10
    df["mid"] = df.circle & inside(df.z)
    df["core"] = df.circle & (df.z > .25) & (df.z < .75)
    df["any_mid"] = (df.pieces == 1) & inside(df.z)
    if paper:
        df["per64"] = df.circle & inside(df.cx/64)
        df["unseen"] = df.circle & inside(df.cx, 12, 51)
        tx, ty, err = np.array([matching(im) for im in scaled]).T
        df["tx"], df["ty"], df["rel"] = tx, ty, err
        df["tz"] = tx/63
        df["template"] = err < .30
        df["strict"] = (err < .10) & inside(tx/63)
    else:
        if original is None:
            from pilot import data
            original = data.judge(img, data.library("position"), .06)
        df["tz"], df["mse"], df["template"] = original
    df["tmid"] = df.template & inside(df.tz)
    df["tcore"] = df.template & (df.tz > .25) & (df.tz < .75)
    return df


def summary(df):
    return dict(n=len(df), none=int((df.pieces == 0).sum()), multi=int((df.pieces > 1).sum()),
                **{k: int(df[k].sum()) for k in ("circle", "mid", "any_mid", "core", "template",
                                                 "tmid", "tcore", "per64", "unseen", "strict")
                   if k in df})


def validate():
    from source import gen_img_circle, ROOT
    from pilot import data
    rng = np.random.default_rng(2162)
    results = []
    for size in (64, 16):
        blank = (np.zeros((1, 64, 64, 3), dtype=np.uint8) if size == 64 else
                 -np.ones((1, 16, 16), dtype="f4"))
        if size == 64:
            centers = np.array([(i, j) for i in range(2, 62) for j in range(2, 62)])
            z = centers[:, 0] / 63
            images = np.stack([np.asarray(gen_img_circle(64, xy, 2)) for xy in centers])
            both = np.maximum(images[:600], images[-600:])
        else:
            z, a, b = rng.uniform(size=(3, 5000))
            images = np.stack([data.render("position", *args) for args in zip(z, a, b)]).astype("f4")
            both = np.maximum(images[z <= .2][:600], images[z >= .8][:600])
        # Distinct objects or blank should never be counted as middle.
        for split, x in [("end", images[~inside(z)]), ("middle", images[inside(z)]),
                         ("core", images[(z > .25) & (z < .75)]), ("blank", blank),
                         ("two", both)]:
            df = evaluate(x)
            row = dict(side=size, test=split, **summary(df))
            if split in ("blank", "two"):
                assert row["mid"] == 0 and row["tmid"] == 0
            if size == 64 and split in ("end", "middle"):
                assert row["mid"] == row["strict"] == row["tmid"] == len(x) * (split == "middle")
            results.append(row)
    table = pd.DataFrame(results)
    table.to_csv(ROOT / "gap/results/detector_control.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    validate()
