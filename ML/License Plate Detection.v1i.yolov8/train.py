from ultralytics import YOLO

# Load pretrained YOLOv8 model
model = YOLO("yolov8n.pt")

# Train on NEW dataset
model.train(
    data=r"C:\Users\Priybrat Prusty\OneDrive\Desktop\ML\License Plate Detection.v1i.yolov8\data.yaml"
,
    epochs=50,
    imgsz=640,
    batch=16,
    device=0,
    workers=0,
    cache=True   # GPU
)
