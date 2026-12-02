"""Annotates a recorded kitchen clip with the PPE model on every frame.

Boxes are held for a few frames after their last detection so they don't flicker, and the
PPE VIOLATION banner appears only when a missing item has been seen in at least half of
the last second of frames. Writes the clip (1280x720 H.264) plus a JSON summary.

    python annotate_clip.py <in.mp4> <out.mp4> "<kitchen name>"
"""
import collections, json, os, subprocess, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

src, out, kitchen = sys.argv[1:4]
MODEL_PATH = os.environ.get("MODEL_PATH", "models/ppe_model.pt")
CONF, IMGSZ, HOLD = 0.30, 1280, 6
OK_COL, BAD_COL = (34, 197, 94), (239, 68, 68)
def font(name, size):
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()
F_TAG, F_BANNER, F_PANEL, F_CAP = font("arialbd.ttf", 16), font("arialbd.ttf", 32), font("arialbd.ttf", 17), font("consola.ttf", 17)

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(src)
fps = cap.get(cv2.CAP_PROP_FPS) or 20
W, H = 1280, 720
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
                        "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", "24", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", out], stdin=subprocess.PIPE)
held = []                                    # [x1,y1,x2,y2,name,conf,frames_left]
recent = collections.deque(maxlen=max(1, int(fps)))
seen = collections.Counter()
alarm_frames = frames = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    f = cv2.resize(f, (W, H))
    r = model.predict(f, conf=CONF, imgsz=IMGSZ, verbose=False)[0]
    fresh = [[*b, r.names[c], p, HOLD] for b, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist())]
    for d in fresh:
        seen[d[4]] += 1
    # keep a held box only if no fresh box of the same class now overlaps it
    def overlaps(a, b):
        return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])
    held = fresh + [[*h[:6], h[6] - 1] for h in held if h[6] > 1 and not any(d[4] == h[4] and overlaps(d, h) for d in fresh)]
    recent.append(any(d[4].startswith("no_") for d in fresh))
    alarm = sum(recent) >= max(2, len(recent) // 2)
    alarm_frames += alarm; frames += 1
    img = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).convert("RGBA")
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    n_ok = n_bad = 0
    for x1, y1, x2, y2, name, p, _ in held:
        bad = name.startswith("no_"); n_bad += bad; n_ok += not bad
        col = BAD_COL if bad else OK_COL
        label = f"{name.replace('_', ' ').upper()} {p:.0%}"
        d.rectangle([x1, y1, x2, y2], outline=col + (255,), width=3)
        tw = d.textlength(label, font=F_TAG); ty = y1 - 22 if y1 >= 22 else y1
        d.rectangle([x1, ty, x1 + tw + 10, ty + 21], fill=col + (255,))
        d.text((x1 + 5, ty + 2), label, font=F_TAG, fill=(255, 255, 255, 255))
    lines = [f"PPE OK: {n_ok}", f"MISSING PPE: {n_bad}"]
    pw = max(d.textlength(l, font=F_PANEL) for l in lines)
    d.rectangle([W - pw - 44, 60, W - 20, 60 + 28 * len(lines) + 14], fill=(18, 20, 24, 210))
    for k, l in enumerate(lines):
        d.text((W - pw - 32, 69 + 28 * k), l, font=F_PANEL, fill=(255, 255, 255, 255))
    cap_txt = f"REC  DODO PIZZA · {kitchen.upper()} · KITCHEN"
    cw = d.textlength(cap_txt, font=F_CAP)
    d.rectangle([W - cw - 52, 16, W - 20, 44], fill=(18, 20, 24, 210))
    d.ellipse([W - cw - 42, 25, W - cw - 32, 35], fill=(239, 68, 68, 255))
    d.text((W - cw - 26, 20), cap_txt[5:], font=F_CAP, fill=(255, 255, 255, 255))
    if alarm:
        bt = "PPE VIOLATION"
        bw = d.textlength(bt, font=F_BANNER)
        d.rectangle([(W - bw) / 2 - 28, H - 80, (W + bw) / 2 + 28, H - 30], fill=(204, 20, 20, 255))
        d.text(((W - bw) / 2, H - 74), bt, font=F_BANNER, fill=(255, 255, 255, 255))
    enc.stdin.write(Image.alpha_composite(img, over).convert("RGB").tobytes())
enc.stdin.close(); enc.wait()
summary = {"kitchen": kitchen, "seconds": round(frames / fps, 1), "frames": frames,
           "violation_seconds": round(alarm_frames / fps, 1),
           "detections": {k: v for k, v in seen.most_common()}}
json.dump(summary, open(out.replace(".mp4", ".json"), "w"))
print(json.dumps(summary))
