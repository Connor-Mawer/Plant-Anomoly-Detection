from pathlib import Path

from ultralytics import YOLO



model = YOLO("yolo11n-seg.pt")

model.train(
    task='segment',      # Explicitly set to segmentation task
    data="data-seg.yaml",
    epochs=100,
    imgsz=896,
    batch=16,
    device='mps',  # Use Apple Silicon GPU for faster training (Remove if not on Apple Silicon)
    name="v11_seg_imgsz896",
    resume=False,
    show_boxes=False,
    retina_masks=True, #makes the masks clearer

    # Augmentation parameters
    fliplr=0.5,         # Random horizontal flip
    flipud=0.5,         # Random vertical flip
    mosaic=0,           # Mosaic augmentation
    scale=0.1,          # Random scaling (±10%) - helps with algae size variations
    hsv_h=0.015,        # Slight hue variation for lighting robustness
    hsv_s=0.7,          # Saturation augmentation
    hsv_v=0.4,          # Brightness/value augmentation
    translate=0.1,
    copy_paste=0.5,
)
