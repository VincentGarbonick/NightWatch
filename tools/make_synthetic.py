#!/usr/bin/env python3
"""Generate synthetic CCTV .ts footage with known events, for testing.

    make_synthetic.py OUTDIR            night footage (default)
    make_synthetic.py OUTDIR harsh      noisier, lower-bitrate night clip
    make_synthetic.py OUTDIR day        daytime footage

Night: a cheap webcam in the dark: very dark, noisy colour, low-bitrate H.264
with keyframe pulsing, an OSD clock, a swaying branch and a blinking LED, plus
real events (cars with headlights, a faint walker, a porch light, a moth).

Day: a bright street with texture, a tree thrashing in the wind, auto-exposure
drift and an OSD clock, real events (cars, a person with a cast shadow, a dog),
and traps that must NOT be reported: a cloud shadow sweeping across the scene
and the sun coming out (whole-scene brightness jump). ground_truth.json lists
traps with "negative": true.
"""
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

FPS = 15


def add_blob(img, cx, cy, sx, sy, amp, ch=None):
    """Add an anisotropic gaussian blob to img (float32 HxWx3) in place."""
    h, w = img.shape[:2]
    x0, x1 = int(max(0, cx - 3 * sx)), int(min(w, cx + 3 * sx + 1))
    y0, y1 = int(max(0, cy - 3 * sy)), int(min(h, cy + 3 * sy + 1))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    g = amp * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2) / 2)
    if ch is None:
        img[y0:y1, x0:x1, :] += g[..., None]
    else:
        img[y0:y1, x0:x1, ch] += g


def make_background(w, h, rng):
    """A dark suburban street: sky, house silhouette, yard, road, kerb."""
    s = w / 640.0
    bg = np.zeros((h, w), np.float32)
    yy = np.arange(h, dtype=np.float32)[:, None]
    bg += 6 + 6 * (1 - yy / h)                       # faint sky glow
    road_top, road_bot = int(230 * s), int(290 * s)
    bg[road_top:road_bot, :] = 14                    # road a bit lighter
    bg[road_bot:road_bot + int(4 * s), :] = 22       # kerb line
    bg[int(150 * s):road_top, :] += 4                # yard
    # house silhouette on the right with a dark window
    cv2.rectangle(bg, (int(470 * s), int(60 * s)), (int(620 * s), int(200 * s)), 18, -1)
    cv2.rectangle(bg, (int(500 * s), int(100 * s)), (int(530 * s), int(140 * s)), 9, -1)
    bg = cv2.GaussianBlur(bg, (0, 0), 1.2 * s)
    bg += rng.normal(0, 1.5, bg.shape).astype(np.float32)   # fixed texture
    col = np.stack([bg * 1.05, bg * 1.0, bg * 0.9], axis=-1)  # slight colour cast
    return col


def car(img, t, t0, t1, w, s, direction=+1, y=None):
    """Car with headlights/beam cone moving across the road."""
    if not (t0 <= t <= t1):
        return
    p = (t - t0) / (t1 - t0)
    margin = 120 * s
    x = -margin + p * (w + 2 * margin) if direction > 0 else w + margin - p * (w + 2 * margin)
    y = y if y is not None else 258 * s
    # dark body
    bx0 = int(x - direction * 60 * s)
    cv2.rectangle(img, (min(bx0, int(x)), int(y - 12 * s)), (max(bx0, int(x)), int(y + 8 * s)),
                  (26, 26, 26), -1)
    # beam cone on the road ahead + glare
    add_blob(img, x + direction * 70 * s, y + 6 * s, 70 * s, 14 * s, 55)
    add_blob(img, x, y, 22 * s, 14 * s, 70)
    # headlights
    for dy in (-5 * s, 5 * s):
        add_blob(img, x, y + dy, 3 * s, 2.5 * s, 240)
    # red tail lights at the back
    add_blob(img, bx0, y, 2.5 * s, 2.5 * s, 160, ch=2)


def render(path, w, h, dur, start_dt, events, seed, noise=1.0, rate=1.0, flicker=0.0):
    rng = np.random.default_rng(seed)
    s = w / 640.0
    bg = make_background(w, h, rng)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-b:v", f"{int(450 * s * s * rate)}k",
           "-maxrate", f"{int(600 * s * s * rate)}k", "-bufsize", f"{int(1200 * s * s * rate)}k",
           "-g", "30", "-pix_fmt", "yuv420p", "-f", "mpegts", str(path)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(dur * FPS)
    for i in range(n):
        t = i / FPS
        img = bg.copy()
        # chronic distractor 1: branch swaying in the top-left corner
        sway = 4 * s * np.sin(2 * np.pi * 0.45 * t) + 2 * s * np.sin(2 * np.pi * 1.3 * t)
        for k in range(5):
            add_blob(img, (40 + 18 * k) * s + sway * (k / 4), (70 + 6 * k) * s, 9 * s, 3 * s, 10)
        # chronic distractor 2: blinking LED (1 Hz)
        if (t % 1.0) < 0.5:
            add_blob(img, 60 * s, 320 * s, 1.5 * s, 1.5 * s, 150, ch=1)
        for ev in events:
            kind, t0, t1 = ev["kind"], ev["t0"], ev["t1"]
            if kind == "car_lr":
                car(img, t, t0, t1, w, s, +1)
            elif kind == "car_rl":
                car(img, t, t0, t1, w, s, -1)
            elif kind == "walker" and t0 <= t <= t1:
                p = (t - t0) / (t1 - t0)
                x = (150 + 180 * p) * s
                y = (200 + 1.5 * np.sin(2 * np.pi * 1.6 * t)) * s
                add_blob(img, x, y, 5 * s, 14 * s, 9)
            elif kind == "porch_light" and t0 <= t <= t1:
                add_blob(img, 545 * s, 150 * s, 85 * s, 60 * s, 65)
                add_blob(img, 545 * s, 92 * s, 3 * s, 3 * s, 220)
            elif kind == "moth" and t0 <= t <= t1:
                mx = (300 + 60 * np.sin(17 * t) + 30 * np.cos(29 * t)) * s
                my = (150 + 40 * np.cos(13 * t)) * s
                add_blob(img, mx, my, 22 * s, 18 * s, 110)
        # sensor noise (luma + chroma)
        img += rng.normal(0, 3.5 * noise, (h, w, 1)).astype(np.float32)
        img += rng.normal(0, 2.0 * noise, (h, w, 3)).astype(np.float32)
        if flicker:
            gain = getattr(render, "_gain", 0.0) * 0.9 + rng.normal(0, flicker)
            render._gain = gain
            img += gain
        frame = np.clip(img, 0, 255).astype(np.uint8)
        # OSD clock
        stamp = (start_dt + timedelta(seconds=int(t))).strftime("%Y-%m-%d %H:%M:%S")
        org = (int(10 * s), int(25 * s))
        cv2.putText(frame, stamp, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (0, 0, 0), max(1, int(3 * s)), cv2.LINE_AA)
        cv2.putText(frame, stamp, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (235, 235, 235), max(1, int(1 * s)), cv2.LINE_AA)
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    ff.wait()


HARSH = [dict(name="20261103_013000_harsh.ts", w=640, h=360, dur=90,
              start=datetime(2026, 11, 3, 1, 30, 0), seed=3, noise=2.0, rate=0.5, flicker=0.8,
              events=[dict(kind="car_lr", t0=30, t1=33), dict(kind="walker", t0=50, t1=65)])]


# --------------------------------------------------------------------------- daytime


def make_day_background(w, h, rng):
    s = w / 640.0
    img = np.zeros((h, w, 3), np.float32)
    yy = np.arange(h, dtype=np.float32)[:, None]
    sky_bot = int(120 * s)
    sky = np.array([235, 205, 160], np.float32)            # BGR light blue
    img[:sky_bot] = sky * (0.92 + 0.08 * (yy[:sky_bot] / sky_bot))[..., None]
    img[sky_bot:int(230 * s)] = (70, 140, 95)                 # lawn
    img[int(230 * s):int(290 * s)] = (112, 112, 116)          # road
    img[int(290 * s):int(300 * s)] = (175, 178, 180)          # kerb / sidewalk
    img[int(300 * s):] = (80, 150, 105)                       # near lawn
    # road markings
    for x in range(0, w, int(60 * s)):
        cv2.rectangle(img, (x, int(258 * s)), (x + int(28 * s), int(261 * s)), (200, 205, 210), -1)
    # house with windows and roof
    cv2.rectangle(img, (int(470 * s), int(70 * s)), (int(620 * s), int(205 * s)), (150, 185, 215), -1)
    pts = np.array([[int(460 * s), int(72 * s)], [int(545 * s), int(30 * s)], [int(630 * s), int(72 * s)]])
    cv2.fillPoly(img, [pts], (70, 70, 110))
    for wx in (495, 570):
        cv2.rectangle(img, (int(wx * s), int(100 * s)), (int((wx + 30) * s), int(140 * s)), (90, 80, 60), -1)
    cv2.rectangle(img, (int(530 * s), int(150 * s)), (int(555 * s), int(205 * s)), (60, 80, 120), -1)
    # tree trunk (canopy drawn per frame)
    cv2.rectangle(img, (int(95 * s), int(110 * s)), (int(108 * s), int(205 * s)), (40, 60, 90), -1)
    tex = rng.normal(0, 7, (h, w, 1)).astype(np.float32)          # fixed texture (grass, asphalt)
    tex = cv2.GaussianBlur(tex, (0, 0), 0.8)[..., None] if tex.ndim == 3 else tex
    img[sky_bot:] += tex[sky_bot:]
    return cv2.GaussianBlur(img, (0, 0), 0.7)


def _darken(img, cx, cy, sx, sy, depth):
    """Multiply a soft elliptical region by (1 - depth*g)."""
    h, w = img.shape[:2]
    x0, x1 = int(max(0, cx - 3 * sx)), int(min(w, cx + 3 * sx + 1))
    y0, y1 = int(max(0, cy - 3 * sy)), int(min(h, cy + 3 * sy + 1))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    g = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2) / 2)
    img[y0:y1, x0:x1, :] *= (1.0 - depth * g)[..., None]


def day_car(img, t, t0, t1, w, s, direction, color):
    if not (t0 <= t <= t1):
        return
    p = (t - t0) / (t1 - t0)
    margin = 90 * s
    x = -margin + p * (w + 2 * margin) if direction > 0 else w + margin - p * (w + 2 * margin)
    y = 268 * s
    L, H = 72 * s, 22 * s
    x0, x1 = (x - L, x) if direction > 0 else (x, x + L)
    sh = img[int(y + 4 * s):int(y + 12 * s), max(0, int(x0 - 4 * s)):max(0, int(x1 + 10 * s))]
    sh *= 0.55                                                    # shadow under the car
    cv2.rectangle(img, (int(x0), int(y - H)), (int(x1), int(y)), color, -1)
    cv2.rectangle(img, (int(x0 + 14 * s), int(y - H - 12 * s)), (int(x1 - 14 * s), int(y - H)), color, -1)
    cv2.rectangle(img, (int(x0 + 18 * s), int(y - H - 9 * s)), (int(x1 - 18 * s), int(y - H)), (60, 50, 40), -1)
    for wx in (x0 + 14 * s, x1 - 14 * s):
        cv2.circle(img, (int(wx), int(y)), int(6 * s), (25, 25, 25), -1)


def render_day(path, w, h, dur, start_dt, events, seed):
    rng = np.random.default_rng(seed)
    s = w / 640.0
    bg = make_day_background(w, h, rng)
    leaf_tex = rng.normal(0, 18, (int(140 * s), int(170 * s))).astype(np.float32)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "veryfast", "-b:v", f"{int(1100 * s * s)}k",
           "-maxrate", f"{int(1400 * s * s)}k", "-bufsize", f"{int(2800 * s * s)}k",
           "-g", "30", "-pix_fmt", "yuv420p", "-f", "mpegts", str(path)]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(dur * FPS)
    gain_walk = 0.0
    for i in range(n):
        t = i / FPS
        img = bg.copy()
        # trap 1: tree canopy thrashing in gusty wind (all the time)
        gust = 1.0 + 0.8 * max(0.0, np.sin(2 * np.pi * t / 23.0))
        sway = gust * (5 * s * np.sin(2 * np.pi * 0.6 * t) + 2.5 * s * np.sin(2 * np.pi * 1.7 * t))
        cx, cy = 102 * s + sway, 85 * s
        canopy = np.zeros((h, w), np.float32)
        for k, (dx, dy, r) in enumerate([(0, 0, 48), (-35, 18, 34), (34, 15, 36), (-12, -28, 30), (20, -24, 28)]):
            jx = sway * (0.6 + 0.15 * k)
            cv2.circle(canopy, (int(cx + dx * s + jx), int(cy + dy * s)), int(r * s), 1.0, -1)
        canopy = cv2.GaussianBlur(canopy, (0, 0), 2.0 * s)
        lt = np.zeros((h, w), np.float32)
        oy, ox = int(15 * s), max(0, int(cx - 85 * s))
        hh, ww = min(leaf_tex.shape[0], h - oy), min(leaf_tex.shape[1], w - ox)
        lt[oy:oy + hh, ox:ox + ww] = np.roll(leaf_tex, int(sway * 2), axis=1)[:hh, :ww]
        leaf = np.stack([45 + lt, 105 + lt, 60 + lt * 0.8], axis=-1)
        img = img * (1 - canopy[..., None]) + leaf * canopy[..., None]
        for ev in events:
            kind, t0, t1 = ev["kind"], ev["t0"], ev["t1"]
            if kind == "car_lr":
                day_car(img, t, t0, t1, w, s, +1, (40, 40, 190))
            elif kind == "car_rl":
                day_car(img, t, t0, t1, w, s, -1, (170, 110, 40))
            elif kind == "car_white":
                day_car(img, t, t0, t1, w, s, +1, (238, 240, 242))
            elif kind == "walker" and t0 <= t <= t1:
                p = (t - t0) / (t1 - t0)
                x, y = (160 + 200 * p) * s, 205 * s
                _darken(img, x + 14 * s, y + 13 * s, 16 * s, 3.5 * s, 0.45)       # cast shadow
                step = np.sin(2 * np.pi * 1.8 * t)
                cv2.line(img, (int(x - 2 * s), int(y)), (int(x - 2 * s + 3 * s * step), int(y + 12 * s)), (60, 45, 40), max(1, int(3 * s)))
                cv2.line(img, (int(x + 2 * s), int(y)), (int(x + 2 * s - 3 * s * step), int(y + 12 * s)), (60, 45, 40), max(1, int(3 * s)))
                cv2.ellipse(img, (int(x), int(y - 9 * s)), (int(5 * s), int(10 * s)), 0, 0, 360, (130, 70, 45), -1)
                cv2.circle(img, (int(x), int(y - 22 * s)), int(4 * s), (140, 170, 215), -1)
            elif kind == "dog" and t0 <= t <= t1:
                p = (t - t0) / (t1 - t0)
                x, y = (80 + 440 * p) * s, (222 + 2 * np.sin(2 * np.pi * 4 * t)) * s
                cv2.ellipse(img, (int(x), int(y)), (int(9 * s), int(5 * s)), 0, 0, 360, (40, 85, 135), -1)
                cv2.circle(img, (int(x + 9 * s), int(y - 4 * s)), int(3.5 * s), (40, 85, 135), -1)
            elif kind == "cloud_shadow" and t0 <= t <= t1:
                p = (t - t0) / (t1 - t0)
                _darken(img, (-250 + p * (w / s + 500)) * s, 200 * s, 170 * s, 110 * s, 0.38)
        # trap 2: sun comes out (whole-scene brightness jump), trap 3: auto-exposure drift
        g = 1.0 + 0.05 * np.sin(2 * np.pi * t / 40.0)
        gain_walk = 0.97 * gain_walk + rng.normal(0, 0.004)
        g += gain_walk
        for ev in events:
            if ev["kind"] == "sun_step" and t >= ev["t0"]:
                g *= 1.0 + 0.22 * min(1.0, (t - ev["t0"]) / max(0.1, ev["t1"] - ev["t0"]))
        img = img * g
        img += rng.normal(0, 2.2, (h, w, 1)).astype(np.float32)
        frame = np.clip(img, 0, 255).astype(np.uint8)
        stamp = (start_dt + timedelta(seconds=int(t))).strftime("%Y-%m-%d %H:%M:%S")
        org = (int(10 * s), int(25 * s))
        th = max(1, int(1 * s))
        for ox in (-1, 0, 1):          # outline = offset copies (thicker strokes change letter spacing)
            for oy in (-1, 0, 1):
                if ox or oy:
                    cv2.putText(frame, stamp, (org[0] + ox, org[1] + oy), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s,
                                (0, 0, 0), th, cv2.LINE_AA)
        cv2.putText(frame, stamp, org, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (245, 245, 245), th, cv2.LINE_AA)
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    ff.wait()


DAY = [dict(name="2026-11-04_13-00-00-000000.ts", w=640, h=360, dur=150,
            start=datetime(2026, 11, 4, 13, 0, 0), seed=11,
            events=[dict(kind="car_lr", t0=15, t1=19),
                    dict(kind="walker", t0=30, t1=45),
                    dict(kind="dog", t0=60, t1=62.5),
                    dict(kind="cloud_shadow", t0=70, t1=100, negative=True),
                    dict(kind="sun_step", t0=110, t1=111, negative=True),
                    dict(kind="car_rl", t0=125, t1=128),
                    dict(kind="car_white", t0=138, t1=142)]),
       dict(name="2026-11-04_13-02-30-000000.ts", w=960, h=540, dur=70,
            start=datetime(2026, 11, 4, 13, 2, 30), seed=12,
            events=[dict(kind="cloud_shadow", t0=8, t1=30, negative=True),
                    dict(kind="sun_step", t0=45, t1=45.6, negative=True)])]


def main(outdir, which="normal"):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    specs = [
        dict(name="2026-11-02_23-00-00-000000.ts", w=640, h=360, dur=180,
             start=datetime(2026, 11, 2, 23, 0, 0), seed=1,
             events=[dict(kind="car_lr", t0=20, t1=24),
                     dict(kind="walker", t0=55, t1=70),
                     dict(kind="porch_light", t0=95, t1=125),
                     dict(kind="car_rl", t0=140, t1=142.5),
                     dict(kind="moth", t0=160, t1=161.2)]),
        dict(name="2026-11-02_23-03-00-000000.ts", w=960, h=540, dur=120,
             start=datetime(2026, 11, 2, 23, 3, 0), seed=2,
             events=[dict(kind="car_lr", t0=80, t1=83.5)]),
    ]
    if which == "harsh":
        specs = HARSH
    elif which == "day":
        specs = DAY
    truth = {}
    for sp in specs:
        print("rendering", sp["name"], file=sys.stderr)
        if which == "day":
            render_day(out / sp["name"], sp["w"], sp["h"], sp["dur"], sp["start"], sp["events"], sp["seed"])
        else:
            render(out / sp["name"], sp["w"], sp["h"], sp["dur"], sp["start"], sp["events"], sp["seed"],
                   sp.get("noise", 1.0), sp.get("rate", 1.0), sp.get("flicker", 0.0))
        truth[sp["name"]] = sp["events"]
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "testdata", sys.argv[2] if len(sys.argv) > 2 else "normal")
