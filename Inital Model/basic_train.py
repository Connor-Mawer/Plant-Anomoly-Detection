from ultralytics.data.converter import convert_coco
from pathlib import Path

# Convert COCO annotations for each split (train/valid/test)
for split in ["train", "valid", "test"]:
    labels_dir = Path(split)
    if not labels_dir.exists():
        print(f"Skipping {split}: directory not found ({labels_dir})")
        continue

    print(f"Converting {split}...")
    convert_coco(
        labels_dir=str(labels_dir),
        save_dir=f"coco_converted/{split}",
        use_segments=True,
        use_keypoints=False,
        cls91to80=False,
    )

print("Done.")
