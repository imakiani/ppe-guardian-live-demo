"""Builds the ~75 s demo video (1280x720, 25 fps) from the dashboard screenshot, the
annotated clips and the incident snapshots.

    python make_demo_video.py docs/demo.mp4
"""
import glob, json, os, subprocess, sys
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1]
W, H, FPS = 1280, 720, 25
BG, ACC, INK, MUT = (10, 12, 16), (244, 124, 32), (236, 239, 243), (150, 160, 172)
def f(name, size):
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()
H1, H2, BODY, SMALL, MONO = f("segoeuib.ttf", 58), f("segoeuib.ttf", 34), f("segoeui.ttf", 26), f("segoeui.ttf", 20), f("consola.ttf", 22)
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                        "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "21", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
def emit(img, n=1):
    b = img.convert("RGB").tobytes()
    for _ in range(n):
        enc.stdin.write(b)

def card(title, lines, seconds, kicker=None):
    for k in range(int(seconds * FPS)):
        img = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(img)
        a = min(1, k / 10)
        y = 230
        if kicker:
            d.text((110, y - 50), kicker, font=SMALL, fill=ACC)
        d.text((110, y), title, font=H1, fill=tuple(int(c * a + 10 * (1 - a)) for c in INK))
        for i, ln in enumerate(lines):
            d.text((110, y + 95 + i * 42), ln, font=BODY, fill=MUT)
        d.rectangle([110, y - 14, 170, y - 10], fill=ACC)
        emit(img)

def caption(img, title, sub, top=False):
    # clips keep the bottom free for their own PPE VIOLATION banner, so their caption sits top-left
    d = ImageDraw.Draw(img, "RGBA")
    x2 = 1000 if top else W - 30
    y1 = 20 if top else H - 120
    d.rectangle([30, y1, x2, y1 + 90], fill=(10, 12, 16, 225))
    d.rectangle([30, y1, 38, y1 + 90], fill=ACC + (255,))
    d.text((58, y1 + 8), title, font=H2, fill=INK)
    d.text((58, y1 + 52), sub, font=SMALL, fill=(205, 210, 218))
    return img

def still(path, seconds, title, sub, zoom=1.08):
    src = Image.open(path).convert("RGB")
    n = int(seconds * FPS)
    for k in range(n):
        z = 1 + (zoom - 1) * k / n                               # slow push-in
        sw, sh = int(src.width / z), int(src.height / z)
        x0, y0 = (src.width - sw) // 2, 0
        frame = src.crop((x0, y0, x0 + sw, y0 + int(sw * H / W))).resize((W, H), Image.LANCZOS)
        emit(caption(frame, title, sub))

def clip(path, seconds, title, sub, start=0):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    for k in range(int(seconds * FPS)):
        idx = min(len(frames) - 1, int((start + k / FPS) * fps))
        img = Image.fromarray(cv2.cvtColor(cv2.resize(frames[idx], (W, H)), cv2.COLOR_BGR2RGB))
        if k < 3.5 * FPS:                                       # caption first, then the clear view
            img = caption(img, title, sub, top=True)
        elif k < 4.0 * FPS:                                     # quick fade out
            a = 1 - (k - 3.5 * FPS) / (0.5 * FPS)
            img = Image.blend(img, caption(img.copy(), title, sub, top=True), a)
        emit(img)

def montage(paths, seconds, title, sub):
    ims = [Image.open(p).convert("RGB").resize((400, 225)) for p in paths[:6]]
    for k in range(int(seconds * FPS)):
        img = Image.new("RGB", (W, H), BG)
        for i, im in enumerate(ims):
            if k >= i * 6:
                img.paste(im, (40 + (i % 3) * 410, 60 + (i // 3) * 245))
        emit(caption(img, title, sub))

summ = {c: json.load(open(f"web/clips/{c}.json")) for c in ("tyumen", "berdsk", "ulyanovsk")}
card("PPE Guardian", ["Real-time kitchen safety monitoring with computer vision",
                      "Gloves, hairnets and masks, checked on every worker"], 4, kicker="AI FOR FOOD SAFETY")
card("The problem", ["A missing glove, hairnet or mask is a food-safety risk.",
                     "Managers can't watch every camera all day,",
                     "so violations go unnoticed and nothing is recorded."], 6)
card("The solution", ["Use the cameras a kitchen already has.",
                      "An AI model checks PPE on every frame,",
                      "flags violations and saves photo evidence."], 5)
still("docs/dashboard.png", 9, "Live on 8 real kitchens", "Public Dodo Pizza kitchen cameras, analysed by our PPE model as they stream")
t = summ["tyumen"]
clip("web/clips/tyumen.mp4", 14, "Tyumen kitchen: violation detected",
     f"No mask flagged; violation on screen {t['violation_seconds']} s of {t['seconds']} s. Gloves and hairnet detected too.", start=4)
clip("web/clips/berdsk.mp4", 10, "Berdsk kitchen: gloves worn, mask missing",
     "Green = PPE worn, red = PPE missing. The banner only fires when it persists.", start=6)
clip("web/clips/ulyanovsk.mp4", 9, "Ulyanovsk kitchen: gloves on, mask missing",
     "Gloves detected on both hands; the model also flags the missing mask.", start=8)
snaps = sorted(glob.glob("web/live/incidents/*.jpg"), key=os.path.getmtime)[-6:]
if snaps:
    montage(snaps, 6, "Every incident saved with evidence", "A snapshot of the exact moment, logged per kitchen")
card("Who it's for", ["Restaurant chains, pizza and fast-food kitchens,",
                      "food factories and their food-safety teams."], 4)
card("Try it", ["github.com/imakiani/ppe-guardian-live-demo",
                "Python · YOLO · OpenCV · HTML/JS dashboard",
                "Ahsan Hameed Kayani · MS AI, Bahria University"], 5, kicker="OPEN SOURCE DEMO")
enc.stdin.close(); enc.wait()
print("wrote", OUT)
