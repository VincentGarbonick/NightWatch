"""Low-light motion / light-event detector.

Pipeline per analysed frame (default 5 fps, 320 px wide grey):

1. Dark boost: gamma 0.5 lifts the shadows so dim changes register.
2. Slow background (EMA, ~4 s) with a *per-pixel* noise estimate, so noisy
   areas need a bigger change and clean areas can trigger on small ones.
3. Chronic-motion suppression: pixels that are "changed" a large fraction of
   the time (OSD clock digits, blinking LEDs, swaying branches, flicker) are
   learnt and ignored automatically.
4. Blobs are tracked across frames. A blob only becomes an event once it has
   either *moved* a meaningful distance (cars, people, animals) or it is a
   large lighting change (porch light, headlights sweeping a wall). This kills
   one-off static changes such as clock digits rolling over and compression pops.
5. Active frames are merged into events (with a gap tolerance), and each event
   gets a brightened thumbnail of its strongest frame with boxes drawn on it.
"""
from __future__ import annotations

import math
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import gpu, system
from .media import MediaError, ProbeInfo, file_clock, probe

# --------------------------------------------------------------------------- settings


@dataclass
class Settings:
    # detection
    sensitivity: int = 6                 # 1 (only obvious) .. 10 (very twitchy)
    min_object_pct: float = 0.05         # smallest blob, % of frame area
    analysis_fps: float = 5.0
    analysis_width: int = 320
    scene: str = "night"                 # night (low-light pipeline) | day (MOG2 + shadow pipeline)
    dark_boost: bool = True              # night: lift shadows before detecting
    day_shadows: bool = True             # day: detect and ignore moving shadows
    auto_suppress: bool = True           # learn & ignore constantly-changing pixels
    scene_only: bool = False             # drop events whose lighting doesn't match the scene
    night_threshold: int = 70            # mean luma (0-255) above which a scene is "bright"
    ignore_regions: list = field(default_factory=list)   # [[x, y, w, h], ...] normalised 0-1
    min_event_s: float = 0.8
    merge_gap_s: float = 3.0
    clock_source: str = "auto"           # auto | filename | mtime | none
    # platform / hardware
    platform: str = ""                   # windows | linux ("" = not chosen yet)
    gpu: str = "auto"                    # auto | nvidia | amd | intel | none
    ffmpeg_dir: str = ""                 # optional folder containing ffmpeg/ffprobe
    show_setup: bool = True              # show the platform/GPU window when the GUI starts
    jobs: int = 2                        # files analysed in parallel
    # output
    mode: str = "timestamps"             # timestamps | compile
    pre_roll_s: float = 2.0
    post_roll_s: float = 3.0
    overlay: bool = True                 # burn file name + clock into compilation
    brighten_output: bool = True
    fast_copy: bool = False              # stream-copy (keyframe-aligned) instead of re-encode
    keep_clips: bool = False
    crf: int = 23

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        s = cls()
        d = dict(d or {})
        if "night_only" in d and "scene_only" not in d:      # v0.1/0.2 settings
            d["scene_only"] = d.pop("night_only")
        for k, v in d.items():
            if hasattr(s, k):
                default = getattr(s, k)
                try:
                    if isinstance(default, bool):
                        v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
                    elif isinstance(default, int):
                        v = int(v)
                    elif isinstance(default, float):
                        v = float(v)
                    elif isinstance(default, list):
                        v = [list(map(float, r)) for r in v]
                except (TypeError, ValueError):
                    continue
                setattr(s, k, v)
        return s

    # derived detector parameters
    @property
    def k_noise(self) -> float:
        return 7.0 - 0.5 * max(1, min(10, self.sensitivity))      # 6.5 .. 2.0

    @property
    def floor(self) -> float:
        return 12.0 - 1.0 * max(1, min(10, self.sensitivity))     # 11 .. 2 (boosted grey levels)

    @property
    def mog_var_threshold(self) -> float:
        """Day mode: MOG2 variance threshold, 48 (sens 1) .. 7 (sens 10); OpenCV's default 16 ~ sens 6."""
        f = (max(1, min(10, self.sensitivity)) - 1) / 9.0
        return float(math.exp(math.log(48.0) * (1 - f) + math.log(7.0) * f))

    @property
    def is_day(self) -> bool:
        return self.scene == "day"


# --------------------------------------------------------------------------- results


@dataclass
class Event:
    file: str
    index: int
    start: float              # seconds from start of file (unpadded activity)
    end: float
    peak_t: float
    peak_area_pct: float
    kind: str
    kinds: list
    clock_start: datetime | None = None
    thumb_jpeg: bytes | None = field(default=None, repr=False)
    thumb_path: str | None = None
    comp_t: float | None = None     # position in the compilation video, if one was made

    @property
    def duration(self) -> float:
        return self.end - self.start

    def clock_at(self, t: float) -> datetime | None:
        if self.clock_start is None:
            return None
        return self.clock_start + timedelta(seconds=t - self.start)


@dataclass
class FileResult:
    path: str
    info: ProbeInfo | None
    clock: datetime | None
    events: list
    error: str | None = None
    elapsed: float = 0.0
    frames: int = 0
    dark_fraction: float = 0.0
    suppressed_pct: float = 0.0
    decoder: str = "CPU"


class Cancelled(Exception):
    pass


# --------------------------------------------------------------------------- tracking


class _Track:
    __slots__ = ("id", "birth", "last", "ox", "oy", "cx", "cy", "bbox", "age", "max_disp",
                 "big_frames", "confirmed", "bright", "max_area", "dsign", "history",
                 "first_active", "sudden", "path")

    def __init__(self, tid, idx, cx, cy, bbox, area, bright, dsign, area_pct):
        self.id = tid
        self.birth = idx
        self.last = idx
        self.ox, self.oy = cx, cy
        self.cx, self.cy = cx, cy
        self.bbox = bbox
        self.age = 1
        self.max_disp = 0.0
        self.big_frames = 0
        self.confirmed = False
        self.bright = bright
        self.max_area = area
        self.dsign = dsign
        self.history = [(idx, area_pct)]
        self.first_active = None
        self.sudden = False       # became large within its first two frames (light switched)
        self.path = 0.0           # distance the centroid has travelled (for straightness)


def _overlap(a, b, pad):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax - pad > bx + bw or bx > ax + aw + pad or ay - pad > by + bh or by > ay + ah + pad)


# --------------------------------------------------------------------------- segmenters


class _SegOut:
    __slots__ = ("fg", "d", "shift", "skip", "shadow", "jitter", "cur", "ref")

    def __init__(self, fg, d=None, shift=0.0, skip=False, shadow=None, jitter=None, cur=None, ref=None):
        self.fg, self.d, self.shift, self.skip, self.shadow, self.jitter = fg, d, shift, skip, shadow, jitter
        self.cur, self.ref = cur, ref


class _NightSegmenter:
    """Low-light foreground: dark boost, per-pixel noise model, gain compensation."""
    kind = "night"

    def __init__(self, S, aw, ah, afps, keep):
        self.S, self.keep = S, keep
        self.a_bg = 1.0 / (4.0 * afps)            # background time constant ~4 s
        self.a_noise = 1.0 / (10.0 * afps)
        self.a_chronic = 1.0 / (120.0 * afps)     # chronic-activity window ~2 min
        self.warm_frames = int(2.0 * afps)
        self.suppress_after = int(5 * afps)
        self.k, self.floor = S.k_noise, S.floor
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.bg = self.noise = self.chronic = None
        self.sup_frac = 0.0

    def step(self, small, raw, idx) -> _SegOut:
        S = self.S
        g = cv2.LUT(raw, _BOOST) if S.dark_boost else raw
        f = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)
        if self.bg is None:
            self.bg = f.copy()
            self.noise = np.full_like(f, 1.5)
            self.chronic = np.zeros_like(f)
        bg, noise = self.bg, self.noise
        d = f - bg
        # Global gain compensation: cheap webcams "breathe" (auto-exposure, keyframe
        # pops). Remove the frame-wide median shift; flag big jumps as global light changes.
        shift = float(np.median(d[::3, ::3]))
        d -= shift
        ad = np.abs(d)
        thr = self.k * noise + self.floor
        fg_raw = ad > thr
        if idx < self.warm_frames:
            noise += (ad - noise) / (idx + 1)
            np.maximum(noise, 0.5, out=noise)
        else:
            upd = ~fg_raw
            noise[upd] += self.a_noise * (np.minimum(ad[upd], thr[upd]) - noise[upd])
            np.maximum(noise, 0.5, out=noise)
        bg += self.a_bg * (f - bg)
        ac = max(1.0 / (idx + 1), self.a_chronic)
        self.chronic += ac * (fg_raw.astype(np.float32) - self.chronic)
        fg = (fg_raw & self.keep).astype(np.uint8)
        self.sup_frac = 0.0
        if S.auto_suppress and idx >= self.suppress_after:
            sup = cv2.dilate((self.chronic > 0.3).astype(np.uint8), self.k_open)
            fg[sup > 0] = 0
            self.sup_frac = float(sup.mean())
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close)
        return _SegOut(fg, d=d, shift=shift)


class _DaySegmenter:
    """Daylight foreground: the classic pipeline.

    local illumination normalisation -> MOG2 background subtraction (multi-modal,
    so swaying leaves become part of the background) with shadow detection -> drop
    shadows -> chronic-motion suppression -> morphology. Two day-specific guards:

    * Illumination normalisation uses a coarse grid of *median* brightness ratios
      against a slow reference image. Soft, large-scale changes (cloud shadows,
      the sun coming out, auto-exposure) divide out; objects much smaller than a
      grid cell barely move a cell's median, so they survive.
    * A "flicker zone" map: pixels that keep flipping between changed/unchanged
      (thrashing leaves, rippling water, flags). Blobs that sit inside a flicker
      zone are ignored. A car passing flips a road pixel twice; a branch in wind
      flips it constantly, so the two separate cleanly.

    * Overlay mask: burned-in text (clock, camera name) is white-on-black, a contrast
      natural scenes almost never have, near the top or bottom edge. Those spots are
      found in the reference image, joined into text lines and ignored.
    * Texture check: a lighting change scales what is already there, so the local
      pattern (grass, asphalt, brickwork) still correlates with the remembered scene.
      A real object replaces the pattern. Blobs whose patch correlates strongly with
      the reference image, or where neither image has any texture, are lighting.

    Sudden whole-scene changes that survive normalisation skip detection and speed up
    learning instead of producing events.
    """
    GRID = (8, 5)
    kind = "day"

    def __init__(self, S, aw, ah, afps, keep):
        self.S, self.keep = S, keep
        self.afps = afps
        self.mog = cv2.createBackgroundSubtractorMOG2(history=int(90 * afps),
                                                      varThreshold=S.mog_var_threshold,
                                                      detectShadows=bool(S.day_shadows))
        if S.day_shadows:
            self.mog.setShadowThreshold(0.5)
            self.mog.setShadowValue(127)
        # Flat, clean areas (sky, walls) learn a tiny variance and then trip on any residual
        # lighting error; give every pixel a minimum tolerance (sigma ~3.5 grey levels).
        self.mog.setVarMin(12.0)
        self.a_ref = 1.0 / (180.0 * afps)         # exposure reference follows over ~3 min
        self.a_chronic = 1.0 / (120.0 * afps)
        self.warm_frames = int(3.0 * afps)
        self.suppress_after = int(8 * afps)
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.ref = None
        self.chronic = np.zeros((ah, aw), np.float32)
        self.flicker = np.zeros((ah, aw), np.float32)
        self.a_flicker = 1.0 / (60.0 * afps)
        self.prev_fg = None
        self.k_zone = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.k_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        self.zone_after = self.warm_frames
        self.overlay = None
        self.overlay_every = max(1, int(2 * afps))
        self.k_line = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        self.k_ov = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.band = np.zeros((ah, aw), np.uint8)
        self.band[:max(1, int(0.15 * ah))] = 1
        self.band[int(0.85 * ah):] = 1
        self.boost = 0
        self.sup_frac = 0.0
        self.aw, self.ah = aw, ah

    def _gain_map(self, rf: np.ndarray) -> np.ndarray:
        gw, gh = self.GRID
        sub = (self.ref[::4, ::4] / rf[::4, ::4])
        h, w = sub.shape
        ch, cw = max(1, h // gh), max(1, w // gw)
        cells = sub[:ch * gh, :cw * gw].reshape(gh, ch, gw, cw).transpose(0, 2, 1, 3).reshape(gh, gw, -1)
        med = np.median(cells, axis=2).astype(np.float32)
        gmap = cv2.resize(med, (self.aw, self.ah), interpolation=cv2.INTER_LINEAR)
        return np.clip(gmap, 0.6, 1.7)

    def step(self, small, raw, idx) -> _SegOut:
        S = self.S
        rf = raw.astype(np.float32) + 1.0
        if self.ref is None:
            self.ref = rf.copy()
        gmap = self._gain_map(rf)
        # Clipped highlights (and burned-in white OSD text) don't change with the light,
        # so they are left as they are.
        # (white now *and* in the reference = overlay/clipped; a sky that just got brighter isn't)
        hi = cv2.dilate(((raw >= 238) & (self.ref >= 230)).astype(np.uint8), self.k_open)
        gmap = np.where(hi > 0, 1.0, gmap).astype(np.float32)
        frame = np.clip(small.astype(np.float32) * gmap[..., None], 0, 255).astype(np.uint8)
        self.ref += self.a_ref * (rf - self.ref)
        frame = cv2.GaussianBlur(frame, (3, 3), 0)

        lr = 0.08 if self.boost > 0 else -1
        m = self.mog.apply(frame, learningRate=lr)
        fg_raw = m == 255
        shadow = (m == 127) if S.day_shadows else None
        changed = float(np.count_nonzero(m)) / m.size
        skip = False
        if idx >= self.warm_frames and changed > 0.35:
            self.boost = int(2 * self.afps)       # relearn quickly; don't call it an event
            skip = True
        elif self.boost > 0:
            self.boost -= 1
            skip = changed > 0.15
        ac = max(1.0 / (idx + 1), self.a_chronic)
        af = max(1.0 / (idx + 1), self.a_flicker)
        if not skip:
            self.chronic += ac * (fg_raw.astype(np.float32) - self.chronic)
            if self.prev_fg is not None:
                self.flicker += af * ((fg_raw != self.prev_fg).astype(np.float32) - self.flicker)
        self.prev_fg = fg_raw
        jitter = None
        if S.auto_suppress and idx >= self.zone_after:
            # flickering pixels, grown and with their interior filled: a whole tree is one zone
            jitter = cv2.dilate((self.flicker > 0.05).astype(np.uint8), self.k_zone)
            jitter = cv2.morphologyEx(jitter, cv2.MORPH_CLOSE, self.k_fill)
        cur = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if idx >= self.warm_frames and (self.overlay is None or idx % self.overlay_every == 0):
            r8 = np.clip(self.ref, 0, 255).astype(np.uint8)
            local_range = cv2.subtract(cv2.dilate(r8, self.k_open), cv2.erode(r8, self.k_open))
            cand = ((local_range > 150) & (self.band > 0)).astype(np.uint8)
            cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, self.k_line)
            self.overlay = cv2.dilate(cand, self.k_ov)
        fg = (fg_raw & self.keep).astype(np.uint8)
        if self.overlay is not None:
            fg[self.overlay > 0] = 0
        # Clipped pixels (an over-exposed sky, glare) have lost their true colour, so a
        # change there says nothing; objects still show through their unclipped parts.
        fg[small.max(axis=2) >= 250] = 0
        self.sup_frac = 0.0
        if S.auto_suppress and idx >= self.suppress_after:
            sup = cv2.dilate((self.chronic > 0.3).astype(np.uint8), self.k_open)
            fg[sup > 0] = 0
            self.sup_frac = float(sup.mean())
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close)
        return _SegOut(fg, skip=skip or idx < self.warm_frames, shadow=shadow,
                       jitter=jitter, cur=cur, ref=self.ref)


# --------------------------------------------------------------------------- analysis


def _gamma_lut(g: float) -> np.ndarray:
    return np.array([((i / 255.0) ** g) * 255.0 for i in range(256)], np.uint8)


_BOOST = _gamma_lut(0.5)
_THUMB_LUT = _gamma_lut(0.45)


def _even(x: float) -> int:
    return max(2, int(round(x / 2.0)) * 2)


def analyze(path: str, settings: Settings,
            progress: Callable[[float], None] | None = None,
            cancel: threading.Event | None = None,
            debug_video: str | None = None,
            log: Callable[[str], None] | None = None) -> FileResult:
    """Analyse one video file and return its events."""
    t_start = time.time()
    path = str(path)
    try:
        info = probe(path)
    except MediaError as e:
        return FileResult(path, None, None, [], error=str(e))
    clock = file_clock(path, info, settings.clock_source)
    if info.width <= 0 or info.height <= 0:
        return FileResult(path, info, clock, [], error="Could not read video dimensions")

    S = settings
    afps = max(1.0, min(float(S.analysis_fps), info.fps or 30.0))
    tw = _even(min(max(640, _even(min(S.analysis_width, info.width)) * 2), info.width))
    th = _even(tw * info.height / info.width)
    chain = gpu.choose_decoder(path, info, S.gpu, afps, tw, th, log)
    res, rc = _analyze_with(path, S, info, clock, chain, t_start, progress, cancel, debug_video)
    if chain.is_gpu and rc not in (0, None) and (res.error or res.frames < 0.9 * info.duration * afps):
        if log:
            log(f"{Path(path).name}: GPU decode ({chain.name}) stopped early; re-running on the CPU.")
        res, rc = _analyze_with(path, S, info, clock, gpu.CPU_DECODE, t_start, progress, cancel, debug_video)
    return res


def _analyze_with(path, S, info, clock, chain, t_start, progress, cancel, debug_video):
    afps = max(1.0, min(float(S.analysis_fps), info.fps or 30.0))
    aw = _even(min(S.analysis_width, info.width))
    ah = _even(aw * info.height / info.width)
    tw = _even(min(max(640, aw * 2), info.width))
    th = _even(tw * info.height / info.width)
    frame_bytes = tw * th * 3
    expected = max(1, int(info.duration * afps))

    cmd = [system.ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", *chain.input_args,
           "-fflags", "+discardcorrupt", "-err_detect", "ignore_err", "-i", path,
           "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", chain.vf(afps, tw, th),
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    errf = tempfile.TemporaryFile()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf, bufsize=frame_bytes * 2,
                                **system.popen_kw())
    except OSError as e:
        errf.close()
        return FileResult(path, info, clock, [], error=f"Could not run ffmpeg: {e}"), None

    dbg = None
    if debug_video:
        dbg = subprocess.Popen(
            [system.ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
             "-pix_fmt", "bgr24", "-s", f"{aw * 3}x{ah}", "-r", f"{afps:g}", "-i", "-",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", debug_video],
            stdin=subprocess.PIPE, **system.popen_kw())

    # ---- parameters in analysis pixels / frames
    area_px = aw * ah
    diag = math.hypot(aw, ah)
    min_area = max(4, int(area_px * S.min_object_pct / 100.0))
    big_area = int(area_px * 0.015)
    disp_min = 0.015 * diag
    confirm_frames = max(2, int(0.5 * afps + 0.5))
    lost_frames = max(2, int(0.8 * afps + 0.5))
    pad = max(4, int(0.03 * aw))
    day = S.is_day
    max_area = int(area_px * 0.25) if day else area_px + 1   # day: bigger = lighting, not an object

    ignore = np.zeros((ah, aw), np.uint8)
    for r in S.ignore_regions or []:
        x, y, w, h = r
        cv2.rectangle(ignore, (int(x * aw), int(y * ah)),
                      (int(math.ceil((x + w) * aw)), int(math.ceil((y + h) * ah))), 1, -1)
    keep = (ignore == 0)
    seg = (_DaySegmenter if day else _NightSegmenter)(S, aw, ah, afps, keep)
    warm_frames, suppress_after = seg.warm_frames, seg.suppress_after
    floor = S.floor
    active: list[bool] = []
    scores: list[float] = []
    brightness: list[float] = []
    global_runs: list[list] = []        # [start_idx, end_idx, sign]
    tracks: list[_Track] = []
    done_tracks: list[_Track] = []
    next_id = 0
    buckets: dict[int, tuple[float, bytes]] = {}   # 1 s bucket -> (score, jpeg)
    sup_acc = 0.0
    idx = 0
    last_prog = 0.0

    def confirm(tr: _Track, now: int):
        tr.confirmed = True
        tr.first_active = tr.birth
        for (i, a) in tr.history:
            if i < len(active):
                active[i] = True
                scores[i] += a

    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            bgr = np.frombuffer(buf, np.uint8).reshape(th, tw, 3)
            small = cv2.resize(bgr, (aw, ah), interpolation=cv2.INTER_AREA)
            raw = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            brightness.append(float(raw.mean()))
            active.append(False)
            scores.append(0.0)
            so = seg.step(small, raw, idx)
            fg, d, shift = so.fg, so.d, so.shift
            sup_acc += seg.sup_frac

            blobs = []
            if idx >= warm_frames and not so.skip:
                n, labels, stats, cents = cv2.connectedComponentsWithStats(fg, connectivity=8)
                if n > 1:
                    if day:
                        bright_cnt = np.zeros(n, np.int64)          # sunlit scenes are bright everywhere
                        dsum = np.ones(n)
                    else:
                        bright_cnt = np.bincount(labels[(raw >= 200) & (fg > 0)], minlength=n)
                        dsum = np.bincount(labels.ravel(), weights=d.ravel(), minlength=n)
                    for j in range(1, n):
                        area = int(stats[j, cv2.CC_STAT_AREA])
                        if area < min_area or area > max_area:
                            continue
                        bb = tuple(int(v) for v in stats[j, :4])
                        if so.shadow is not None and _shadow_dominated(so.shadow, bb, area, pad):
                            continue
                        if so.jitter is not None and _in_zone(so.jitter, labels, j, bb) >= 0.5:
                            continue
                        if so.cur is not None and _lighting_only(so.cur, so.ref, bb, pad):
                            continue
                        blobs.append(dict(cx=float(cents[j][0]), cy=float(cents[j][1]), bbox=bb,
                                          area=area, bright=bright_cnt[j] > 0,
                                          dsign=1 if dsum[j] >= 0 else -1))

            # ---- associate blobs with tracks
            assigned: dict[int, list] = {}
            new_blobs = []
            for b in blobs:
                best, best_d = None, 1e9
                for ti, tr in enumerate(tracks):
                    if _overlap(tr.bbox, b["bbox"], pad):
                        dd = math.hypot(tr.cx - b["cx"], tr.cy - b["cy"])
                        if dd < best_d:
                            best, best_d = ti, dd
                if best is None:
                    new_blobs.append(b)
                else:
                    assigned.setdefault(best, []).append(b)

            frame_conf_area = 0
            frame_cand_area = 0
            boxes = []
            for ti, bl in assigned.items():
                tr = tracks[ti]
                tot = sum(b["area"] for b in bl)
                px, py = tr.cx, tr.cy
                tr.cx = sum(b["cx"] * b["area"] for b in bl) / tot
                tr.cy = sum(b["cy"] * b["area"] for b in bl) / tot
                tr.path += math.hypot(tr.cx - px, tr.cy - py)
                xs = [b["bbox"][0] for b in bl] + [b["bbox"][0] + b["bbox"][2] for b in bl]
                ys = [b["bbox"][1] for b in bl] + [b["bbox"][1] + b["bbox"][3] for b in bl]
                tr.bbox = (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
                tr.last = idx
                tr.age += 1
                tr.max_disp = max(tr.max_disp, math.hypot(tr.cx - tr.ox, tr.cy - tr.oy))
                tr.max_area = max(tr.max_area, tot)
                tr.bright = tr.bright or any(b["bright"] for b in bl)
                if tot >= big_area:
                    tr.big_frames += 1
                    if tr.age <= 2:
                        tr.sudden = True
                    tr.dsign = 1 if sum(b["dsign"] * b["area"] for b in bl) >= 0 else -1
                tr.history.append((idx, tot / area_px * 100.0))
                if len(tr.history) > 600:
                    tr.history = tr.history[-600:]
                if day:
                    # daylight: real movers make net progress in a consistent direction; leaves,
                    # OSD digits and shadow fringes jitter back and forth
                    net = math.hypot(tr.cx - tr.ox, tr.cy - tr.oy)
                    moving = net >= disp_min and net >= 0.4 * tr.path
                else:
                    moving = tr.max_disp >= disp_min
                if not tr.confirmed and (
                        (tr.age >= confirm_frames and moving) or (tr.big_frames >= 2 and not day)):
                    confirm(tr, idx)
                elif tr.confirmed:
                    active[idx] = True
                    scores[idx] += tot / area_px * 100.0
                if tr.confirmed:
                    frame_conf_area += tot
                else:
                    frame_cand_area += tot
                boxes.append((tr.bbox, tr.confirmed))
            for b in new_blobs:
                tr = _Track(next_id, idx, b["cx"], b["cy"], b["bbox"], b["area"], b["bright"], b["dsign"],
                            b["area"] / area_px * 100.0)
                if b["area"] >= big_area:
                    tr.big_frames = 1
                    tr.sudden = True
                next_id += 1
                tracks.append(tr)
                frame_cand_area += b["area"]
                boxes.append((b["bbox"], False))

            # whole-frame light change (IR switch, floodlight, big auto-exposure step) - night only
            if not day and idx >= warm_frames and abs(shift) > max(10.0, 2.0 * floor):
                active[idx] = True
                scores[idx] += 100.0 * min(1.0, abs(shift) / 50.0)
                sign = 1 if shift > 0 else -1
                if global_runs and global_runs[-1][1] >= idx - 1 and global_runs[-1][2] == sign:
                    global_runs[-1][1] = idx
                else:
                    global_runs.append([idx, idx, sign])

            # retire lost tracks
            alive = []
            for tr in tracks:
                if idx - tr.last > lost_frames:
                    if tr.confirmed:
                        done_tracks.append(tr)
                else:
                    alive.append(tr)
            tracks = alive

            # ---- thumbnail candidate for this 1-second bucket
            score = frame_conf_area + 0.25 * frame_cand_area
            if score > 0:
                bkt = int(idx / afps)
                prev = buckets.get(bkt)
                if prev is None or score > prev[0]:
                    buckets[bkt] = (score, _thumb(bgr, boxes, aw, ah, brighten=not day))
            if idx % int(30 * afps) == 0 and buckets:
                _prune_buckets(buckets, active, idx, afps, S.merge_gap_s)

            if dbg is not None:
                _debug_frame(dbg, small, fg, seg.chronic, boxes, S.auto_suppress and idx >= suppress_after,
                             brighten=not day, shadow=so.shadow, zone=so.jitter)

            idx += 1
            if progress is not None:
                p = min(0.999, idx / expected)
                if p - last_prog >= 0.005:
                    last_prog = p
                    progress(p)
    except Cancelled:
        proc.kill()
        raise
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        proc.wait()
        if dbg is not None:
            dbg.stdin.close()
            dbg.wait()

    rc = proc.returncode
    if idx == 0:
        errf.seek(0)
        msg = errf.read().decode(errors="replace").strip()[:400]
        errf.close()
        return FileResult(path, info, clock, [], error="No frames decoded" + (f": {msg}" if msg else ""),
                          decoder=chain.name), rc
    errf.close()

    done_tracks.extend(t for t in tracks if t.confirmed)
    events = _build_events(path, info, clock, S, afps, active, scores, brightness, buckets, done_tracks, diag,
                           global_runs)
    if progress is not None:
        progress(1.0)
    br = np.asarray(brightness)
    return FileResult(path, info, clock, events, elapsed=time.time() - t_start, frames=idx,
                      dark_fraction=float((br < S.night_threshold).mean()),
                      suppressed_pct=100.0 * sup_acc / max(1, idx - suppress_after), decoder=chain.name), rc


def _shadow_dominated(shadow: np.ndarray, bb, area: int, pad: int) -> bool:
    """Blob sits inside a much larger shadow region: the fringe of a cloud or tree shadow."""
    x, y, w, h = bb
    x0, y0 = max(0, x - pad), max(0, y - pad)
    sh = int(np.count_nonzero(shadow[y0:y + h + pad, x0:x + w + pad]))
    return sh > 2.0 * area


_DESIGN: dict = {}


def _detrend(p: np.ndarray) -> np.ndarray:
    """Remove the best-fit smooth (quadratic) brightness surface: the shape a soft
    shadow edge or a lighting gradient leaves across a patch."""
    h, w = p.shape
    key = (h, w)
    if key not in _DESIGN:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xx = xx.ravel() / max(1, w - 1) - 0.5
        yy = yy.ravel() / max(1, h - 1) - 0.5
        A = np.stack([np.ones_like(xx), xx, yy, xx * xx, yy * yy, xx * yy], 1)
        if len(_DESIGN) > 512:
            _DESIGN.clear()
        _DESIGN[key] = (A, np.linalg.pinv(A))
    A, Ap = _DESIGN[key]
    v = p.ravel()
    return (v - A @ (Ap @ v)).reshape(h, w)


def _detrend_masked(p: np.ndarray, m: np.ndarray) -> np.ndarray:
    """_detrend fitted on (and returning) only the masked pixels."""
    h, w = p.shape
    A = _DESIGN.get((h, w))
    if A is None:
        _detrend(p)
        A = _DESIGN[(h, w)]
    A = A[0][m.ravel()]
    v = p[m]
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    return v - A @ coef


def _lighting_only(cur: np.ndarray, ref: np.ndarray, bb, pad: int) -> bool:
    """True if the patch is the same scene under different light (see _DaySegmenter)."""
    x, y, w, h = bb
    x0, y0 = max(0, x - pad), max(0, y - pad)
    a = cur[y0:y + h + pad, x0:x + w + pad]
    b = ref[y0:y + h + pad, x0:x + w + pad]
    if a.size < 16 or a.shape[0] < 3 or a.shape[1] < 3:
        return False
    # Compare mid-tones only: burned-in OSD text (white strokes, black outline) and
    # clipped highlights don't follow the light and would spoil the comparison.
    m = (a > 16) & (a < 235) & (b > 16) & (b < 235)
    if np.count_nonzero(m) >= max(16, 0.4 * m.size):
        a, b = _detrend_masked(a, m), _detrend_masked(b, m)
    else:
        a, b = _detrend(a).ravel(), _detrend(b).ravel()
    sa, sb = float(np.sqrt((a * a).mean())), float(np.sqrt((b * b).mean()))
    if sa < 2.5 and sb < 2.5:                 # flat in both: only the brightness changed
        return True
    if sa < 1e-3 or sb < 1e-3:
        return False
    ncc = float((a * b).mean()) / (sa * sb)
    return ncc > 0.8


def _in_zone(zone: np.ndarray, labels: np.ndarray, j: int, bb) -> float:
    """Fraction of blob j's pixels that lie inside a flicker zone."""
    x, y, w, h = bb
    m = labels[y:y + h, x:x + w] == j
    tot = int(np.count_nonzero(m))
    return float(np.count_nonzero(zone[y:y + h, x:x + w][m])) / tot if tot else 0.0


def _thumb(bgr: np.ndarray, boxes, aw: int, ah: int, brighten: bool = True) -> bytes:
    img = cv2.LUT(bgr, _THUMB_LUT) if brighten else bgr.copy()
    sx = bgr.shape[1] / aw
    sy = bgr.shape[0] / ah
    for (x, y, w, h), conf in boxes:
        col = (60, 220, 255) if conf else (150, 150, 150)
        cv2.rectangle(img, (int(x * sx) - 2, int(y * sy) - 2), (int((x + w) * sx) + 2, int((y + h) * sy) + 2),
                      col, 2 if conf else 1)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return enc.tobytes() if ok else b""


def _prune_buckets(buckets, active, idx, afps, gap):
    """Drop thumbnail candidates that are far from any confirmed activity."""
    horizon = idx - int(40 * afps)
    for b in list(buckets):
        lo = int(b * afps)
        if lo >= horizon:
            continue
        a0 = max(0, lo - int((gap + 2) * afps))
        a1 = min(len(active), lo + int((gap + 3) * afps))
        if not any(active[a0:a1]):
            del buckets[b]


def _debug_frame(proc, small, fg, chronic, boxes, sup_on, brighten=True, shadow=None, zone=None):
    a = cv2.LUT(small, _THUMB_LUT) if brighten else small.copy()
    for (x, y, w, h), conf in boxes:
        cv2.rectangle(a, (x, y), (x + w, y + h), (60, 220, 255) if conf else (140, 140, 140), 1)
    m = cv2.cvtColor(fg * 255, cv2.COLOR_GRAY2BGR)
    if shadow is not None:
        m[shadow & (fg == 0)] = (110, 70, 70)             # shadows that were ignored
    c = np.clip(chronic * 255, 0, 255).astype(np.uint8)
    c = cv2.applyColorMap(c, cv2.COLORMAP_INFERNO)
    if zone is not None:
        c[zone > 0] = (c[zone > 0] * 0.4 + np.array([0, 120, 255]) * 0.6).astype(np.uint8)
    if sup_on:
        c[chronic > 0.3] = (255, 0, 255)
    try:
        proc.stdin.write(np.hstack([a, m, c]).tobytes())
    except BrokenPipeError:
        pass


_KIND_PRIORITY = ["headlights", "fast motion", "motion", "bright light", "light on", "light off"]


def _track_kind(tr: _Track, afps: float, diag: float, day: bool = False) -> str:
    secs = max(1e-6, tr.age / afps)
    speed = tr.max_disp / diag / secs            # fraction of diagonal per second
    if day:
        return "fast motion" if speed >= 0.12 else "motion"
    if tr.sudden and tr.big_frames >= 2 and tr.max_disp < 0.12 * diag:
        return "light on" if tr.dsign > 0 else "light off"
    if tr.bright:
        return "headlights" if speed >= 0.06 else "bright light"
    return "motion"


def _build_events(path, info, clock, S, afps, active, scores, brightness, buckets, tracks, diag, global_runs=()):
    n = len(active)
    if n == 0:
        return []
    act = np.asarray(active, bool)
    runs = []
    i = 0
    while i < n:
        if act[i]:
            j = i
            while j + 1 < n and act[j + 1]:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    gap = int(S.merge_gap_s * afps)
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    min_len = S.min_event_s * afps
    sc =np.asarray(scores)
    br = np.asarray(brightness)
    events = []
    off = info.video_offset
    for (a, b) in merged:
        if (b - a + 1) < min_len:
            continue
        if S.scene_only:
            pre = br[max(0, a - int(2 * afps)):a + 1]
            if pre.size:
                bright_scene = float(np.median(pre)) > S.night_threshold
                if bright_scene != S.is_day:
                    continue
        peak = a + int(np.argmax(sc[a:b + 1]))
        kinds = set()
        for tr in tracks:
            if tr.first_active is not None and tr.first_active <= b and tr.last >= a:
                kinds.add(_track_kind(tr, afps, diag, S.is_day))
        for g0, g1, sign in global_runs:
            if g0 <= b and g1 >= a:
                kinds.add("light on" if sign > 0 else "light off")
        kinds = sorted(kinds, key=lambda k: _KIND_PRIORITY.index(k) if k in _KIND_PRIORITY else 99)
        start = off + a / afps
        end = off + (b + 1) / afps
        thumb = None
        best = -1.0
        for bkt in range(int(a / afps), int(b / afps) + 1):
            v = buckets.get(bkt)
            if v and v[0] > best:
                best, thumb = v
        ev = Event(file=path, index=len(events) + 1, start=start, end=end, peak_t=off + peak / afps,
                   peak_area_pct=float(sc[peak]), kind=kinds[0] if kinds else "motion", kinds=kinds,
                   clock_start=(clock + timedelta(seconds=start)) if clock else None, thumb_jpeg=thumb)
        events.append(ev)
    return events
