from ultralytics.data.converter import convert_coco

for split in ["train", "valid", "test"]:
    print(f"Converting {split}...")
    convert_coco(
        labels_dir=f"{split}/_annotations.coco.json",
        save_dir=f"coco_converted/{split}",
        use_segments=False,
        use_keypoints=False,
        cls91to80=False,
        
    )

print("Done.")