from ultralytics import YOLO

model = YOLO("yolo26n.pt")  # YOLOv11 Nano - correct name  

model.train(
    data="data.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device='mps',  # Use Apple Silicon GPU for faster training (Remove if not on Apple Silicon)
    name="v26n test",
    resume=True,
    
    # Augmentation parameters
    fliplr=0.5,         # Random horizontal flip 
    flipud=0.5,         # Random vertical flip 
    mosaic=0.5,           # Mosaic augmentation
    scale=0.1,          # Random scaling (±10%) - helps with algae size variations
    hsv_h=0.015,        # Slight hue variation for lighting robustness
    hsv_s=0.7,          # Saturation augmentation
    hsv_v=0.4,          # Brightness/value augmentation
    translate=0.1,
    copy_paste=0.5,
)