import cv2
import time
import numpy as np
from ultralytics import YOLO
import easyocr

# ==================================================
# CONFIG
# ==================================================

VIDEO_PATH = "test_video.mp4"

FRAME_SKIP = 5

VEHICLE_CONF = 0.3
PLATE_CONF = 0.08

PIXEL_THRESHOLD = 10        # movement tolerance (pixels)
TIME_THRESHOLD = 10         # seconds to be considered stationary

# Plate persistence
PLATE_MIN_HITS = 3
PLATE_TTL = 12

# OCR persistence
TEXT_MIN_HITS = 3

# ==================================================
# LOAD MODELS
# ==================================================

vehicle_model = YOLO("yolov8n.pt")
plate_model = YOLO(r"runs\detect\train5\weights\best.pt", task="detect")

vehicle_model.to("cuda")
plate_model.to("cuda")

reader = easyocr.Reader(['en'], gpu=True)

# ==================================================
# VIDEO SETUP
# ==================================================

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Cannot open video file")
    exit()

cv2.namedWindow("Highway Surveillance", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Highway Surveillance", 1280, 720)

# ==================================================
# STATE
# ==================================================

frame_count = 0
prev_time = time.time()

last_position = {}
stationary_time = {}

plate_hits = {}
plate_ttl = {}

plate_text_hits = {}
reported_plates = set()

# ==================================================
# MAIN LOOP
# ==================================================

while True:
    frame_count += 1

    ret, frame = cap.read()
    if not ret:
        break

    # Timing
    now = time.time()
    delta_time = now - prev_time
    prev_time = now

    # --------------------------------------------------
    # VEHICLE DETECTION
    # --------------------------------------------------

    v_results = vehicle_model(
        frame,
        classes=[2, 3, 5, 7],   # car, bike, bus, truck
        conf=VEHICLE_CONF,
        half=True,
        verbose=False
    )

    if v_results[0].boxes is None:
        cv2.imshow("Highway Surveillance", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
        continue

    boxes = v_results[0].boxes.xyxy.cpu().numpy()

    # --------------------------------------------------
    # PROCESS VEHICLES
    # --------------------------------------------------

    for vid, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # -------------------------------
        # STATIONARY CHECK
        # -------------------------------

        if vid in last_position:
            dist = np.linalg.norm(
                np.array((cx, cy)) -
                np.array(last_position[vid])
            )

            if dist < PIXEL_THRESHOLD:
                stationary_time[vid] += delta_time
            else:
                stationary_time[vid] = 0
        else:
            stationary_time[vid] = 0

        last_position[vid] = (cx, cy)

        is_stationary = stationary_time[vid] > TIME_THRESHOLD

        # Draw vehicle box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)

        if not is_stationary:
            continue

        cv2.putText(
            frame,
            "STATIONARY",
            (x1, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1
        )

        # --------------------------------------------------
        # PLATE DETECTION (ONLY WHEN STATIONARY)
        # --------------------------------------------------

        if frame_count % FRAME_SKIP != 0:
            continue

        h = y2 - y1
        pad = int(0.15 * h)

        crop_y1 = max(y1 + h // 3 - pad, 0)
        crop_y2 = min(y2 + pad, frame.shape[0])
        crop_x1 = max(x1 - pad, 0)
        crop_x2 = min(x2 + pad, frame.shape[1])

        vehicle_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]

        p_results = plate_model(
            vehicle_crop,
            conf=PLATE_CONF,
            half=False,   # IMPORTANT for small text
            verbose=False
        )

        if p_results[0].boxes is None:
            continue

        for pb in p_results[0].boxes.xyxy.cpu().numpy():
            px1, py1, px2, py2 = map(int, pb)

            fx1 = crop_x1 + px1
            fy1 = crop_y1 + py1
            fx2 = crop_x1 + px2
            fy2 = crop_y1 + py2

            key = (fx1, fy1, fx2, fy2)

            plate_hits[key] = plate_hits.get(key, 0) + 1
            plate_ttl[key] = PLATE_TTL

    # --------------------------------------------------
    # PLATE PERSISTENCE + OCR
    # --------------------------------------------------

    for key in list(plate_ttl.keys()):
        plate_ttl[key] -= 1

        if plate_ttl[key] <= 0:
            plate_ttl.pop(key)
            plate_hits.pop(key, None)
            continue

        if plate_hits.get(key, 0) < PLATE_MIN_HITS:
            continue

        x1p, y1p, x2p, y2p = key

        cv2.rectangle(frame, (x1p, y1p), (x2p, y2p), (0, 0, 255), 1)

        plate_crop = frame[y1p:y2p, x1p:x2p]
        ocr = reader.readtext(plate_crop)

        if not ocr:
            continue

        text, conf = ocr[0][1], ocr[0][2]

        if conf < 0.4:
            continue

        plate_text_hits[text] = plate_text_hits.get(text, 0) + 1

        if plate_text_hits[text] >= TEXT_MIN_HITS:
            cv2.putText(
                frame,
                text,
                (x1p, y1p - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 0),
                2
            )

            if text not in reported_plates:
                reported_plates.add(text)
                print(f"🚨 REPORTING PLATE: {text}")

    # --------------------------------------------------
    # DISPLAY
    # --------------------------------------------------

    cv2.imshow("Highway Surveillance", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

# ==================================================
# CLEANUP
# ==================================================

cap.release()
cv2.destroyAllWindows()
