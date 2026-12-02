"""PPE Guardian demo worker: live public kitchen cameras -> PPE detection -> dashboard files.

Dodo Pizza publishes live cameras of its kitchens on Ivideon. Every few seconds this
fetches the latest frame of each kitchen in cameras.json, runs the PPE detector
(glove / hairnet / mask and their "no_" versions) and writes:
  web/live/<id>.jpg      the frame with detections drawn
  web/live/status.json   per kitchen: counts, violations, frame time
  web/live/incidents/    an evidence snapshot each time a kitchen shows a violation
                         (at most one per kitchen every COOLDOWN seconds)

    MODEL_PATH=path/to/ppe_model.pt python worker.py
The trained model weights are not part of this repository.
"""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.join(HERE, "web", "live")
os.makedirs(os.path.join(LIVE, "incidents"), exist_ok=True)
if sys.stdout is None or os.environ.get("LOG_TO_FILE") == "1":   # no console (pythonw): log to a file
    sys.stdout = sys.stderr = open(os.path.join(LIVE, "worker.log"), "w", buffering=1)

import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

MODEL_PATH = os.environ.get("MODEL_PATH", "models/ppe_model.pt")
CONF = float(os.environ.get("CONF", "0.30"))
IMGSZ = int(os.environ.get("IMGSZ", "1280"))
INTERVAL = float(os.environ.get("INTERVAL", "2"))
COOLDOWN = 60
CAMS = json.load(open(os.path.join(HERE, "cameras.json")))
URL = "https://openapi-alpha.ivideon.com/cameras/{}:0/live_preview?op=GET&access_token=public&q=2"
OK_COL, BAD_COL = (34, 197, 94), (239, 68, 68)
try:
    FONT = ImageFont.truetype("arialbd.ttf", 20)
except OSError:
    FONT = ImageFont.load_default()

model = YOLO(MODEL_PATH)
status, last_incident, incidents = {}, {}, []
inc_path = os.path.join(LIVE, "incidents.json")
if os.path.exists(inc_path):
    incidents = json.load(open(inc_path))

def fetch(ivideon_id):
    req = urllib.request.Request(URL.format(ivideon_id) + f"&_={time.time()}", headers={"User-Agent": "Mozilla/5.0 (PPE demo)"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return r.read()

def write_json(path, data):
    tmp = path + ".tmp"
    json.dump(data, open(tmp, "w"))
    os.replace(tmp, path)

def fetch_safe(cam):
    try:
        return fetch(cam["ivideon"])
    except Exception as e:
        return e

pool = ThreadPoolExecutor(len(CAMS))
while True:
    frames = list(pool.map(fetch_safe, CAMS))      # all kitchens at once: each is checked every few seconds
    for cam, data in zip(CAMS, frames):
        cid = cam["id"]
        try:
            if isinstance(data, Exception):
                raise data
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("no image (kitchen camera offline)")
            r = model.predict(img, conf=CONF, imgsz=IMGSZ, verbose=False)[0]
            counts, violations = {}, []
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            d = ImageDraw.Draw(pil)
            lw = max(3, img.shape[1] // 400)
            for (x1, y1, x2, y2), c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
                name = r.names[c]
                counts[name] = counts.get(name, 0) + 1
                bad = name.startswith("no_")
                if bad:
                    violations.append(name)
                col = BAD_COL if bad else OK_COL
                label = f"{name.replace('_', ' ').upper()} {p:.0%}"
                d.rectangle([x1, y1, x2, y2], outline=col, width=lw)
                tw = d.textlength(label, font=FONT)
                ty = y1 - 26 if y1 >= 26 else y1
                d.rectangle([x1, ty, x1 + tw + 10, ty + 25], fill=col)
                d.text((x1 + 5, ty + 2), label, font=FONT, fill=(255, 255, 255))
            pil.thumbnail((1280, 720))
            tmp = os.path.join(LIVE, cid + ".tmp.jpg")
            pil.save(tmp, quality=82)
            os.replace(tmp, os.path.join(LIVE, cid + ".jpg"))
            now = datetime.now(timezone.utc)
            status[cid] = {"name": cam["name"], "tz": cam["tz"], "counts": counts, "violations": len(violations),
                           "updated": now.isoformat(timespec="seconds"), "online": True}
            if violations and time.time() - last_incident.get(cid, 0) > COOLDOWN:
                last_incident[cid] = time.time()
                snap = f"incidents/{cid}_{now.strftime('%H%M%S')}.jpg"
                pil.save(os.path.join(LIVE, snap), quality=80)
                incidents.insert(0, {"kitchen": cam["name"], "time": now.isoformat(timespec="seconds"),
                                     "what": sorted(set(v.replace("no_", "no ") for v in violations)), "snapshot": snap})
                del incidents[50:]
                write_json(inc_path, incidents)
            print(datetime.now().strftime("%H:%M:%S"), cid, counts)
        except Exception as e:
            status[cid] = {"name": cam["name"], "tz": cam["tz"], "online": False, "error": str(e)[:120],
                           "updated": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            print(datetime.now().strftime("%H:%M:%S"), cid, "offline:", e)
    write_json(os.path.join(LIVE, "status.json"), status)
    time.sleep(INTERVAL)
