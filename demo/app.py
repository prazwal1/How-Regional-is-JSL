"""Gradio demo for "How Regional is JSL?".

    python demo/app.py                         # local, opens a browser
    python demo/app.py --host 0.0.0.0 --port 7860   # server / Docker
    python demo/app.py --selftest [clip.mp4]

Tabs
  1. Recognize: record or upload a clip of one signer, get the top-5 of the 100 words from the final
     Conformer (outputs/final_model) and the extracted skeleton.
  2. Regional explorer: pick a word; a map of the 7 prefectures coloured by how far each prefecture's
     average sign is from the all-prefecture average, and the averaged skeletons side by side.
  3. Results: unseen-signer accuracy and the cost of an unseen prefecture.

Privacy: tab 2 shows averages over 12 to 20 signers per prefecture and word (demo/assets, built by
demo/build_assets.py). No individual signer, landmark file or corpus video frame is shown or shipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import uuid
from functools import lru_cache
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ASSETS = Path(__file__).resolve().parent / "assets"
MODEL_DIR = Path(os.environ.get("JSL_MODEL_DIR", ROOT / "outputs" / "final_model"))
LENGTH = 64
TMP = Path(tempfile.mkdtemp(prefix="jsl_demo_"))

# Prefectural government offices (GSI), as in src/jslr/analysis/mantel.py: name, latitude, longitude.
PREFECTURES = {
    "GM": ("Gunma", 36.390688, 139.060453), "NR": ("Nara", 34.685274, 135.832861),
    "NS": ("Nagasaki", 32.750040, 129.867251), "FO": ("Fukuoka", 33.606389, 130.417968),
    "IS": ("Ishikawa", 36.594606, 136.625669), "TY": ("Toyama", 36.695265, 137.211305),
    "IK": ("Ibaraki", 36.341737, 140.446824),
}
# Label placement on the map, chosen so neighbouring prefectures (Ishikawa and Toyama, Gunma and Ibaraki,
# Fukuoka and Nagasaki) never overlap.
LABEL_POS = {"NS": "bottom left", "FO": "top center", "NR": "bottom center", "IS": "top left",
             "TY": "top right", "GM": "bottom center", "IK": "middle right"}
WEST_TO_EAST = ["NS", "FO", "NR", "IS", "TY", "GM", "IK"]

# ---------------------------------------------------------------- palette
# Two palettes: the page tells the server whether it is in dark mode (a hidden checkbox set on load), and the
# map, chart and skeleton animations are drawn to match. Light block background #FFFFFF, dark #1F2937.
PALETTES = {
    False: {"bg": "#FFFFFF", "card": "#F9FAFB", "line": "#E5E7EB", "ink": "#111827", "muted": "#6B7280",
            "land": "#F3F4F6", "coast": "#D1D5DB", "band": "#F9FAFB", "grid": "#F3F4F6", "zero": "#D1D5DB",
            "dom": "#E4572E", "oth": "#17808A", "gru": "#9CA3AF"},
    True: {"bg": "#1F2937", "card": "#111827", "line": "#374151", "ink": "#F3F4F6", "muted": "#9CA3AF",
           "land": "#374151", "coast": "#4B5563", "band": "#243041", "grid": "#2B3646", "zero": "#4B5563",
           "dom": "#F0754C", "oth": "#3FB8C2", "gru": "#9CA3AF"},
}
HEAT = [[0.0, "#FFF4E6"], [0.35, "#FDC48A"], [0.7, "#F07C3A"], [1.0, "#B23A12"]]
DETECT_DARK = "(...args) => [...args.slice(0, -1), !!document.querySelector('.dark')]"


def _rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def _mix(a: str, b: str, t: float) -> tuple[int, int, int]:
    """Colour a blended toward b by t (0 = a, 1 = b)."""
    return tuple(round(x + (y - x) * t) for x, y in zip(_rgb(a), _rgb(b)))


# ---------------------------------------------------------------- skeleton drawing
# Feature layout (98 values): 7 pose points, dominant hand (21), other hand (21), each x, y.
# Pose order: nose, dominant shoulder, other shoulder, dominant elbow, other elbow, dominant wrist, other wrist.
POSE_EDGES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20), (5, 9), (9, 13), (13, 17)]
VIEW_AVG = (-1.1, 1.1, -0.85, 1.75)       # x0, x1, y0, y1 in shoulder widths (y grows downward); averages
VIEW_CLIP = (-1.6, 1.6, -1.15, 2.2)       # a webcam clip moves more freely
SS = 2                                    # supersampling factor for smooth lines


@lru_cache(maxsize=4)
def _font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for d in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu", "C:/Windows/Fonts"):
        try:
            return ImageFont.truetype(str(Path(d) / name), size)
        except OSError:
            continue
    for alt in ("arialbd.ttf" if bold else "arial.ttf",):
        try:
            return ImageFont.truetype(alt, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _draw_frame(d: ImageDraw.ImageDraw, seq: np.ndarray, i: int | None, box: tuple, view: tuple, pal: dict) -> None:
    """Draw frame i of one sequence (T, 98) inside box (x0, y0, w, h); with i=None draw only the faded wrist
    trails of the whole sign, which are the same in every frame."""
    bx, by, bw, bh = box
    vx0, vx1, vy0, vy1 = view
    s = min(bw / (vx1 - vx0), bh / (vy1 - vy0))
    ox = bx + (bw - s * (vx1 - vx0)) / 2
    oy = by + (bh - s * (vy1 - vy0)) / 2

    def pt(p):
        return (ox + (p[0] - vx0) * s, oy + (p[1] - vy0) * s)

    def ok(*ps):
        return all(np.isfinite(p).all() for p in ps)

    dom, oth, ink = _rgb(pal["dom"]), _rgb(pal["oth"]), _rgb(pal["ink"])
    if i is not None:
        _draw_skeleton(d, seq[i], pt, ok, s, dom, oth, ink)
        return
    # whole-sign wrist paths, faint, so the movement reads even in a single frame
    for off, col in ((14, _mix(pal["dom"], pal["card"], 0.6)), (56, _mix(pal["oth"], pal["card"], 0.6))):
        path = [pt(f[off:off + 2]) for f in seq if np.isfinite(f[off:off + 2]).all()]
        if len(path) > 1:
            d.line(path, fill=col, width=3 * SS, joint="curve")


def _draw_skeleton(d: ImageDraw.ImageDraw, f: np.ndarray, pt, ok, s: float, dom, oth, ink) -> None:
    """Pose and both hands of one frame (98 values)."""
    pose = f[:14].reshape(7, 2)
    hands = (f[14:56].reshape(21, 2), f[56:98].reshape(21, 2))
    for a, b in POSE_EDGES:
        if ok(pose[a], pose[b]):
            col = ink if (a, b) == (1, 2) else dom if b in (3, 5) else oth
            d.line([pt(pose[a]), pt(pose[b])], fill=col, width=5 * SS)
    for hand, col in zip(hands, (dom, oth)):
        for a, b in HAND_EDGES:
            if ok(hand[a], hand[b]):
                d.line([pt(hand[a]), pt(hand[b])], fill=col, width=3 * SS)
        for p in hand:
            if ok(p):
                x, y = pt(p)
                r = 3.2 * SS
                d.ellipse([x - r, y - r, x + r, y + r], fill=col)
    if ok(pose[0]):
        x, y = pt(pose[0])
        r = s * 0.16
        d.ellipse([x - r, y - r, x + r, y + r], outline=ink, width=3 * SS)


def render_gif(arrs: np.ndarray, titles: list[str], subtitles: list[str], path: Path, cols: int,
               cell: tuple[int, int], view: tuple, dark: bool = False) -> Path:
    """Animate K skeleton sequences (K, T, 98) as cards in a grid; a short last row is centred."""
    k, t = arrs.shape[:2]
    rows = -(-k // cols)
    cw, ch = cell
    gap, head = 14, 58
    W = cols * cw + (cols + 1) * gap
    H = rows * (ch + head) + (rows + 1) * gap
    ft, fs = _font(19 * SS, True), _font(15 * SS)
    pal = PALETTES[bool(dark)]
    cells = []
    base = Image.new("RGB", (W * SS, H * SS), _rgb(pal["bg"]))
    d = ImageDraw.Draw(base)
    for j in range(k):                               # cards, titles and wrist trails do not move
        r, c = divmod(j, cols)
        in_row = min(cols, k - r * cols)
        shift = (cols - in_row) * (cw + gap) / 2
        x0 = gap + c * (cw + gap) + shift
        y0 = gap + r * (ch + head + gap)
        d.rounded_rectangle([x0 * SS, y0 * SS, (x0 + cw) * SS, (y0 + ch + head) * SS], radius=12 * SS,
                            fill=_rgb(pal["card"]), outline=_rgb(pal["line"]), width=SS)
        d.text(((x0 + 14) * SS, (y0 + 10) * SS), titles[j], fill=_rgb(pal["ink"]), font=ft)
        if subtitles[j]:
            d.text(((x0 + 14) * SS, (y0 + 34) * SS), subtitles[j], fill=_rgb(pal["muted"]), font=fs)
        box = ((x0 + 8) * SS, (y0 + head) * SS, (cw - 16) * SS, (ch - 8) * SS)
        _draw_frame(d, arrs[j], None, box, view, pal)
        cells.append(box)
    frames, palette = [], None
    for i in range(t):
        img = base.copy()
        d = ImageDraw.Draw(img)
        for j in range(k):
            _draw_frame(d, arrs[j], i, cells[j], view, pal)
        img = img.reduce(SS)                         # 2x box filter: smooth edges, much faster than LANCZOS
        if palette is None:                          # one palette for the whole animation
            palette = img.quantize(colors=128)
        frames.append(img.quantize(palette=palette, dither=Image.Dither.NONE))
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.tmp.gif")
    frames[0].save(tmp, save_all=True, append_images=frames[1:], duration=[45] * (t - 1) + [600], loop=0,
                   optimize=True)
    os.replace(tmp, path)                            # never serve a half-written file
    return path


# ---------------------------------------------------------------- tab 1: recognize a sign
@lru_cache(maxsize=1)
def load_model():
    import torch

    from jslr.models.conformer import PoseConformer

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    cfg = yaml.safe_load((MODEL_DIR / "config.yaml").read_text())
    labels = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))
    z = np.load(MODEL_DIR / "normalization.npz")
    m = cfg["model"]
    model = PoseConformer(98, len(labels), m["d_model"], m["heads"], m["layers"], m["ffn_dim"], m["kernel"],
                          m["dropout"])
    model.load_state_dict(torch.load(MODEL_DIR / "weights.pt", map_location="cpu"))
    model.eval()
    return model, labels, z["mean"], z["std"]


def predict(x: np.ndarray, top: int = 5) -> dict[str, float]:
    """Top-`top` words with probabilities for one clip of features (64, 98)."""
    import torch

    model, labels, mean, std = load_model()
    with torch.no_grad():
        p = model(torch.tensor((x[None] - mean) / std, dtype=torch.float32)).softmax(dim=1)[0].numpy()
    best = np.argsort(-p)[:top]
    return {labels[str(j)]: float(p[j]) for j in best}


def new_holistic():
    import mediapipe as mp

    return mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                                          refine_face_landmarks=False, min_detection_confidence=0.5,
                                          min_tracking_confidence=0.5)


def frame_landmarks(model, frame_bgr: np.ndarray):
    """Pose and both hands for one BGR frame, with the corpus preprocessing (15% padding, contrast).

    Returns (pose, left, right) in normalised frame coordinates; a part that was not found is None.
    """
    import cv2

    from jslr.data.extract import N_HAND, POSE_IDS, _pick, _unpad, prepare

    scale = 720 / max(frame_bgr.shape[:2])
    if scale < 1:
        frame_bgr = cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = frame_bgr.shape[:2]
    prepared, px, py = prepare(frame_bgr)
    size, pad = (prepared.shape[1], prepared.shape[0]), (px, py)
    res = model.process(cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB))
    return (_unpad(_pick(res.pose_landmarks, POSE_IDS, 3, True), size, pad, (w, h)),
            _unpad(_pick(res.left_hand_landmarks, list(range(N_HAND)), 3), size, pad, (w, h)),
            _unpad(_pick(res.right_hand_landmarks, list(range(N_HAND)), 3), size, pad, (w, h)))


def stack_landmarks(frames: list[tuple]) -> tuple[dict, float]:
    """Per-frame (pose, left, right) tuples to the stored landmark format, plus the share of frames with a hand."""
    from jslr.data.extract import N_HAND, POSE_IDS, _stack, fill_gaps

    pose, left, right = zip(*frames)
    lm = {"pose": _stack(pose, (len(POSE_IDS), 4)), "left_hand": _stack(left, (N_HAND, 3)),
          "right_hand": _stack(right, (N_HAND, 3))}
    lm["left_src"], lm["right_src"] = fill_gaps(lm["left_hand"]), fill_gaps(lm["right_hand"])
    fill_gaps(lm["pose"])
    seen = float(np.mean(~np.isnan(lm["left_hand"][:, 0, 0]) | ~np.isnan(lm["right_hand"][:, 0, 0])))
    return lm, seen


def landmarks_from_video(path: str, mirror: bool = False, max_seconds: float = 15.0) -> tuple[dict, float]:
    """Landmarks of the one signer in a clip, in the stored format of src/jslr/data/extract.py.

    Same preprocessing as the corpus pipeline, applied to the whole frame instead of a half-frame crop.
    """
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("Cannot open the video. Try an .mp4 or .webm file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = 1 if fps <= 35 else 2
    model, frames, i = new_holistic(), [], 0
    try:
        while i < max_seconds * fps and cap.grab():
            if i % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                frames.append(frame_landmarks(model, cv2.flip(frame, 1) if mirror else frame))
            i += 1
    finally:
        cap.release()
        model.close()
    if len(frames) < 8:
        raise RuntimeError("The clip is too short. Record at least one second.")
    return stack_landmarks(frames)


def _chip(text: str, tone: str) -> str:
    return f'<span class="chip {tone}">{text}</span>'


def classify(lm: dict, hand: str) -> tuple[dict[str, float], np.ndarray, float]:
    """Top-5 words, the 64-frame features and the share of frames with the signing hand, or ValueError."""
    from jslr.data.features import normalise_clip, resample

    res = normalise_clip(lm, hand.lower())
    if res is None:
        raise ValueError("Head and both shoulders were not found. Sit facing the camera with your shoulders in view.")
    feat, present = res
    x = resample(feat, LENGTH)
    return predict(x), x, float(present[:, 0].mean())


def recognize(video: str | None, hand: str, mirror: bool, dark: bool = False):

    if not video:
        raise gr.Error("Record or upload a clip first.")
    try:
        lm, seen = landmarks_from_video(video, mirror)
        probs, x, dom_seen = classify(lm, hand)
    except (RuntimeError, ValueError) as e:
        raise gr.Error(str(e)) from e
    gif = render_gif(x[None], ["Extracted skeleton"], ["64 frames, shoulder-normalised"],
                     TMP / f"clip_{uuid.uuid4().hex}.gif", 1, (440, 420), VIEW_CLIP, dark)
    chips = [_chip(f"Hands found {seen:.0%}", "good" if seen >= 0.7 else "warn"),
             _chip(f"Signing hand {dom_seen:.0%}", "good" if dom_seen >= 0.7 else "warn")]
    tip = ("The signing hand was visible in under 70% of frames, so expect a weak result. Check the hand "
           "setting and keep the hand in view." if dom_seen < 0.7 else
           "Start and end with hands resting low; the model saw one sign per clip.")
    return probs, str(gif), f'<div class="chips">{"".join(chips)}</div><p class="muted">{tip}</p>'


# ---------------------------------------------------------------- tab 2: regional explorer
@lru_cache(maxsize=1)
def explorer_data():
    z = np.load(ASSETS / "mean_skeletons.npz")
    mean, sig, prefs = z["mean"].astype(np.float32), z["n_signers"], [str(p) for p in z["prefectures"]]
    var = pd.read_csv(ASSETS / "word_variation.csv").sort_values("item_id").reset_index(drop=True)
    pts = mean.reshape(*mean.shape[:3], 49, 2)
    consensus = pts.mean(axis=0, keepdims=True)
    dist = np.linalg.norm(pts - consensus, axis=-1).mean(axis=(2, 3))          # (prefectures, words)
    assert len(var) == 100 and (var.item_id.to_numpy() == np.arange(1, 101)).all()
    var["rank"] = var.excess.rank(ascending=False, method="first").astype(int)
    return mean, sig, prefs, var, dist


@lru_cache(maxsize=1)
def japan_outline() -> list[np.ndarray]:
    return [np.asarray(p) for p in json.loads((ASSETS / "japan_outline.json").read_text())["polygons"]]


def _base_layout(fig, height: int, pal: dict) -> None:
    fig.update_layout(height=height, margin={"l": 10, "r": 10, "t": 10, "b": 10},
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font={"family": "Inter, system-ui, sans-serif", "color": pal["ink"], "size": 13},
                      showlegend=False,
                      hoverlabel={"bgcolor": pal["card"], "bordercolor": pal["line"], "font_color": pal["ink"]})


def map_figure(w: int, dark: bool = False):
    import plotly.graph_objects as go

    pal = PALETTES[bool(dark)]
    _, sig, prefs, _, dist = explorer_data()
    fig = go.Figure()
    for poly in japan_outline():
        fig.add_trace(go.Scatter(x=poly[:, 0], y=poly[:, 1], fill="toself", mode="lines", hoverinfo="skip",
                                 line={"color": pal["coast"], "width": 0.8}, fillcolor=pal["land"]))
    d = dist[:, w]
    order = np.argsort(-d)
    rank = {prefs[j]: r + 1 for r, j in enumerate(order)}
    fig.add_trace(go.Scatter(
        x=[PREFECTURES[p][2] for p in prefs], y=[PREFECTURES[p][1] for p in prefs], mode="markers+text",
        text=[PREFECTURES[p][0] for p in prefs], textposition=[LABEL_POS[p] for p in prefs],
        textfont={"size": 12, "color": pal["ink"]},
        marker=dict(size=20, color=d, colorscale=HEAT, cmin=0, cmax=float(dist.max()),
                    line={"color": pal["ink"] if not dark else pal["bg"], "width": 1},
                    colorbar=dict(title=dict(text="Distance from national average", side="top",
                                             font={"size": 11, "color": pal["muted"]}),
                                  orientation="h", thickness=8, len=0.42, x=0.97, xanchor="right", y=0.06,
                                  yanchor="bottom", outlinewidth=0, tickfont={"size": 10, "color": pal["muted"]})),
        customdata=np.stack([d, [sig[j, w] for j in range(len(prefs))], [rank[p] for p in prefs]], axis=1),
        hovertemplate="<b>%{text}</b><br>distance %{customdata[0]:.3f}<br>"
                      "%{customdata[1]:.0f} signers averaged<br>rank %{customdata[2]:.0f} of 7<extra></extra>"))
    _base_layout(fig, 440, pal)
    fig.update_xaxes(range=[127.2, 142.6], visible=False, fixedrange=True)
    fig.update_yaxes(range=[31.0, 38.6], visible=False, scaleanchor="x", scaleratio=1.22, fixedrange=True)
    return fig


def _stat(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="stat"><div class="stat-label">{label}</div><div class="stat-value">{value}</div>'
            f'<div class="stat-sub">{sub}</div></div>')


def explore(word: str, dark: bool = False):
    mean, sig, prefs, var, dist = explorer_data()
    row = var[var.word == word].iloc[0]
    w = int(row.item_id) - 1                                  # position of the word in the skeleton arrays
    order = [prefs.index(p) for p in WEST_TO_EAST]
    gif = TMP / f"word_{w}_{'dark' if dark else 'light'}.gif"
    if not gif.exists():
        render_gif(mean[order, w], [PREFECTURES[prefs[j]][0] for j in order],
                   [f"average of {sig[j, w]} signers" for j in order], gif, 4, (250, 240), VIEW_AVG, dark)
    hi, lo = prefs[int(dist[:, w].argmax())], prefs[int(dist[:, w].argmin())]
    stats = ('<div class="stats">'
             + _stat("Regional variation", f"{row.excess:.3f}", "excess over permutation null")
             + _stat("Rank", f"#{row['rank']}", "of 100, 1 = most regional")
             + _stat("Most distinct", PREFECTURES[hi][0], f"distance {dist[:, w].max():.3f}")
             + _stat("Most typical", PREFECTURES[lo][0], f"distance {dist[:, w].min():.3f}")
             + "</div>")
    return stats, map_figure(w, dark), str(gif)


def explore_loading(word: str):
    """Clear the old word at once, so the page never shows one word's map next to another word's name."""
    cards = "".join(f'<div class="stat loading"><div class="stat-label">{lab}</div><div class="stat-value">&nbsp;</div>'
                    f'<div class="stat-sub">&nbsp;</div></div>'
                    for lab in ("Regional variation", "Rank", "Most distinct", "Most typical"))
    note = f'<p class="muted" style="margin:8px 2px 0">Loading <b>{word}</b>...</p>'
    return f'<div class="stats">{cards}</div>{note}', None, None


def warm_cache() -> None:
    """Render every word's animation in both colour modes in the background, most regional first."""
    _, _, _, var, _ = explorer_data()
    for word in var.sort_values("rank").word:
        for dark in (False, True):
            try:
                explore(word, dark)
            except Exception as e:  # noqa: BLE001 - warming is best effort; requests still render on demand
                print(f"cache warm-up stopped: {e}")
                return


# ---------------------------------------------------------------- tab 3: results
MODEL_TABLE = pd.DataFrame({
    "Model": ["DTW k-NN", "GRU", "Pose Transformer", "Conformer (this demo)"],
    "Unseen signers top-1 / top-5": ["16.5 / 37.6", "70.9 / 90.3", "73.3 / 89.8", "74.6 / 89.9"],
    "Signer CV top-1": [15.1, 70.2, 71.5, 73.2],
    "Unseen prefecture top-1": [14.7, 67.1, 68.9, 69.4],
    "Drop (points)": [0.4, 3.1, 2.6, 3.8]})
MODEL_NAMES = {"gru": "GRU", "transformer": "Transformer", "conformer": "Conformer"}


def drop_figure(dark: bool = False):
    import plotly.graph_objects as go

    pal = PALETTES[bool(dark)]
    colors = {"gru": pal["gru"], "transformer": pal["oth"], "conformer": pal["dom"]}
    d = pd.read_csv(ASSETS / "lopo_drop.csv", index_col=0)
    names = {"all": "All signers", **{k: v[0] for k, v in PREFECTURES.items()}}
    groups = ["all"] + WEST_TO_EAST                  # top to bottom
    ypos = {g: -i for i, g in enumerate(groups)}
    models = list(dict.fromkeys(d.model))
    fig = go.Figure()
    for i, m in enumerate(models):
        sub = d[d.model == m].set_index("group").reindex([g for g in groups if g in set(d.group)])
        off = ((len(models) - 1) / 2 - i) * 0.22
        fig.add_trace(go.Scatter(
            x=sub["drop"] * 100, y=[ypos[g] + off for g in sub.index], mode="markers", name=MODEL_NAMES.get(m, m),
            marker=dict(size=9, color=colors.get(m, pal["ink"])),
            error_x=dict(type="data", symmetric=False, array=(sub.ci_hi - sub["drop"]) * 100,
                         arrayminus=(sub["drop"] - sub.ci_lo) * 100, color=colors.get(m, pal["ink"]),
                         thickness=1.6, width=0),
            customdata=np.stack([[names[g] for g in sub.index], sub.n_signers], axis=1),
            hovertemplate="%{customdata[0]}: %{x:.1f} points (%{customdata[1]} signers)<extra>"
                          + MODEL_NAMES.get(m, m) + "</extra>"))
    _base_layout(fig, 440, pal)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.07, x=0, font=dict(size=12)),
                      margin=dict(l=10, r=10, t=40, b=40))
    for g in groups[1::2]:
        fig.add_hrect(y0=ypos[g] - 0.5, y1=ypos[g] + 0.5, fillcolor=pal["band"], line_width=0, layer="below")
    fig.add_vline(x=0, line={"color": pal["zero"], "width": 1})
    fig.update_xaxes(title="Top-1 drop when the prefecture is unseen (points)", gridcolor=pal["grid"], zeroline=False)
    fig.update_xaxes(color=pal["muted"])
    fig.update_yaxes(tickvals=[ypos[g] for g in groups], ticktext=[names[g] for g in groups], showgrid=False, zeroline=False,
                     range=[-len(groups) + 0.5, 0.5], fixedrange=True)
    return fig


def model_table_html() -> str:
    head = "".join(f"<th>{c}</th>" for c in MODEL_TABLE.columns)
    rows = "".join("<tr" + (' class="hl"' if "demo" in r.Model else "") + ">"
                   + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in MODEL_TABLE.itertuples(index=False))
    return f'<table class="mt"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>'


# ---------------------------------------------------------------- app
CSS = """
.gradio-container {max-width: 1120px !important; margin: 0 auto !important;}
#hero {padding: 28px 0 8px 0;}
#hero h1 {font-size: 30px; font-weight: 650; letter-spacing: -0.02em; margin: 0 0 6px 0;
  color: var(--body-text-color);}
#hero p {color: var(--body-text-color-subdued); font-size: 15px; margin: 0; max-width: 760px;}
.muted, .muted p {color: var(--body-text-color-subdued) !important; font-size: 13px;}
.chips {display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; min-height: 26px;}
.chip {font-size: 12px; padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border-color-primary);
  color: var(--body-text-color); background: var(--background-fill-secondary);}
.chip.good {background: #ECFDF5; color: #065F46; border-color: #A7F3D0;}
.chip.warn {background: #FFFBEB; color: #92400E; border-color: #FDE68A;}
.dark .chip.good {background: rgba(16, 185, 129, 0.14); color: #6EE7B7; border-color: rgba(110, 231, 183, 0.35);}
.dark .chip.warn {background: rgba(245, 158, 11, 0.14); color: #FCD34D; border-color: rgba(252, 211, 77, 0.35);}
.stats {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px;}
.stat {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 14px 16px;
  background: var(--background-fill-secondary);}
.stat.loading {animation: pulse 1.2s ease-in-out infinite;}
@keyframes pulse {0%, 100% {opacity: 1;} 50% {opacity: 0.45;}}
.stat-label {font-size: 12px; color: var(--body-text-color-subdued); text-transform: uppercase; letter-spacing: 0.04em;}
.stat-value {font-size: 24px; font-weight: 650; color: var(--body-text-color); margin-top: 4px;}
.stat-sub {font-size: 12px; color: var(--body-text-color-subdued); margin-top: 2px; opacity: 0.8;}
.legend-line {font-size: 12px; color: var(--body-text-color-subdued);}
.legend-line b.dom {color: #E4572E;} .legend-line b.oth {color: #17808A;}
.dark .legend-line b.oth {color: #3FB8C2;}
@media (max-width: 720px) {.stats {grid-template-columns: repeat(2, 1fr);}}
footer {display: none !important;}
table.mt {width: 100%; border-collapse: collapse; font-size: 14px; border: none !important; margin: 0 !important;
  box-shadow: none !important; outline: none !important;}
table.mt thead, table.mt tbody, table.mt tr {border: none !important; background: transparent !important;}
table.mt th, table.mt td {border: none !important; border-bottom: 1px solid var(--border-color-primary) !important;
  background: transparent !important; padding: 10px 12px !important; text-align: left;}
table.mt th {font-weight: 600; color: var(--body-text-color-subdued) !important; font-size: 12px;
  text-transform: uppercase; letter-spacing: 0.04em;}
table.mt td {color: var(--body-text-color) !important;}
table.mt tr.hl td {background: rgba(228, 87, 46, 0.10) !important; font-weight: 650;}
"""
HERO = """<div id="hero"><h1>How Regional is JSL?</h1>
<p>Recognizing 100 Japanese Sign Language words for signers the model has never seen, and measuring how much
each sign differs across seven prefectures. Built on the NII JSL Colloquial Corpus.</p></div>"""
LEGEND = ('<div class="legend-line"><b class="dom">Orange</b> signing hand, <b class="oth">teal</b> other hand. '
          'Faint lines trace the wrist path over the whole sign.</div>')
FOOT = ("Research prototype. The model was trained on one studio setup; on unseen corpus signers it reaches about "
        "75% top-1 and 90% top-5, and webcam clips usually score lower. The explorer shows only averages over 12 "
        "to 20 signers. Map distance is a point-by-point comparison of averages, not the DTW score in the report.")


def theme():

    return gr.themes.Base(
        primary_hue=gr.themes.colors.neutral, neutral_hue=gr.themes.colors.gray, radius_size=gr.themes.sizes.radius_md,
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    ).set(button_primary_background_fill="#111827", button_primary_background_fill_hover="#374151",
          button_primary_text_color="#FFFFFF", block_border_width="1px", block_shadow="none",
          block_label_text_size="13px", body_background_fill="#FFFFFF",
          button_primary_background_fill_dark="#F9FAFB", button_primary_background_fill_hover_dark="#E5E7EB",
          button_primary_text_color_dark="#111827")


def build():

    var = explorer_data()[3].sort_values("rank")
    choices = [(f"{r.word}  ·  #{r['rank']}", r.word) for _, r in var.iterrows()]
    first = choices[0][1]
    with gr.Blocks(title="How Regional is JSL?", delete_cache=(1800, 3600)) as demo:
        gr.HTML(HERO)
        dark = gr.Checkbox(False, visible=False)          # set on load from the page's theme
        with gr.Tabs():
            with gr.Tab("Recognize"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        video = gr.Video(sources=["upload", "webcam"], label="One signer, facing the camera",
                                         height=360)
                        with gr.Row():
                            hand = gr.Radio(["Right", "Left"], value="Right", label="Signing hand", scale=2)
                            mirror = gr.Checkbox(False, label="Mirror video", scale=1)
                        go = gr.Button("Recognize sign", variant="primary", size="lg")
                        gr.HTML('<p class="muted">Head and shoulders in view, hands resting low before and after '
                                'the sign. The webcam needs the page to be served over HTTPS.</p>')
                    with gr.Column(scale=6):
                        top5 = gr.Label(num_top_classes=5, label="Top-5 words", show_label=True)
                        status = gr.HTML()
                        skel = gr.Image(label="Skeleton", type="filepath", show_label=False, height=380,
                                        buttons=["download"])
                go.click(recognize, [video, hand, mirror, dark], [top5, skel, status], show_progress="full",
                         show_progress_on=[skel])
            with gr.Tab("Regional explorer"):
                word = gr.Dropdown(choices, value=first, label="Word (sorted from most to least regional)",
                                   filterable=True)
                stats = gr.HTML()
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4):
                        plot = gr.Plot(show_label=False)
                    with gr.Column(scale=6):
                        anim = gr.Image(type="filepath", show_label=False, buttons=["download"])
                        gr.HTML(LEGEND)
                word.change(explore_loading, word, [stats, plot, anim], queue=False, show_progress="hidden") \
                    .then(explore, [word, dark], [stats, plot, anim], show_progress="full",
                          show_progress_on=[plot, anim])
            with gr.Tab("Results"):
                gr.Markdown("#### Accuracy on 100 words (%, chance 1)")
                gr.HTML(model_table_html())
                gr.Markdown("#### Cost of an unseen prefecture\nMean of 3 seeds with 95% intervals over signers. "
                            "Gunma is the clear outlier in every model.")
                drop_plot = gr.Plot(show_label=False)
        gr.HTML(f'<p class="muted" style="margin-top:24px">{FOOT}</p>')

        def init(w: str, is_dark: bool):
            return (is_dark, *explore(w, is_dark), drop_figure(is_dark))

        demo.load(init, [word, dark], [dark, stats, plot, anim, drop_plot], js=DETECT_DARK,
                  show_progress="minimal", show_progress_on=[anim])
    return demo


def selftest(clip: str | None) -> None:
    mean, _, prefs, var, _ = explorer_data()
    ok = 0
    for w in range(0, 100, 7):                       # the average sign of each word should be recognized
        top = next(iter(predict(mean[prefs.index("NR"), w], 1)))
        ok += top == var.word[w]
    print(f"average-skeleton check: {ok}/{len(range(0, 100, 7))} words recognized")
    explore(var.word[3])
    explore(var.word[3], True)
    drop_figure(True)
    print("explorer ok:", len(list(TMP.glob("word_*.gif"))), "gif")
    if clip:
        probs, gif, msg = recognize(clip, "Right", False)
        print(probs, "\n", msg, "\n", gif)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", nargs="?", const="", default=None, metavar="CLIP")
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    ap.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    a = ap.parse_args()
    if a.selftest is not None:
        selftest(a.selftest or None)
        return
    load_model()                                     # load once at start, not on the first request
    if os.environ.get("JSL_WARM_CACHE", "1") != "0":
        import threading

        threading.Thread(target=warm_cache, daemon=True, name="warm-cache").start()
    local = a.host in ("127.0.0.1", "localhost")
    build().queue(default_concurrency_limit=2).launch(
        server_name=a.host, server_port=a.port, share=a.share, inbrowser=local and not a.share,
        theme=theme(), css=CSS, footer_links=[], ssr_mode=False, max_file_size="60mb", show_error=True)


if __name__ == "__main__":
    main()
