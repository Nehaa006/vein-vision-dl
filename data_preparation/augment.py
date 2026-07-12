import os
import cv2
import random

# Define paths
RAW_DIR = "data_preparation/raw_seeds"
MASK_DIR = "data_preparation/mask_seeds"
BASE_OUTPUT_DIR = "dataset"

# Target counts for your dataset splits (adjust these numbers if needed)
TRAIN_COUNT = 400
VAL_COUNT = 100
TEST_COUNT = 50

# Force-verify all destination directories exist
for split in ['train', 'val', 'test']:
    os.makedirs(os.path.join(BASE_OUTPUT_DIR, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(BASE_OUTPUT_DIR, split, "masks"), exist_ok=True)

# 1. FIX: Read both .png and .jpg files cleanly without syntax/slicing errors
seed_images = [f for f in os.listdir(RAW_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

if not seed_images:
    print("❌ Error: No raw seed images found in data_preparation/raw_seeds/")
else:
    print(f"Loaded {len(seed_images)} seed images. Building split profile...")

    # Pre-generate target folder list and shuffle them completely
    assignments = (['train'] * TRAIN_COUNT) + (['val'] * VAL_COUNT) + (['test'] * TEST_COUNT)
    random.shuffle(assignments)

    print("🚀 Running image generation loop...")

    success_counts = {'train': 0, 'val': 0, 'test': 0}

    for idx, split_target in enumerate(assignments):
        filename = random.choice(seed_images)
        
        # Load raw image
        img = cv2.imread(os.path.join(RAW_DIR, filename))
        
        # 2. FIX: Convert whatever extension the image has (.jpg/.png) into .png to match the masks folder
        mask_filename = os.path.splitext(filename)[0] + '.png'
        mask = cv2.imread(os.path.join(MASK_DIR, mask_filename), cv2.IMREAD_GRAYSCALE)
        
        if img is None or mask is None:
            # If a specific match fails, log a warning and skip to avoid crashing
            print(f"[WARN] Could not match raw image '{filename}' with mask '{mask_filename}'. Skipping...")
            continue

        # --- Optional: If your script applies random augmentations (flips/rotations), that logic goes here ---
        # For basic splitting/saving:
        if random.random() > 0.5:
            img = cv2.flip(img, 1)
            mask = cv2.flip(mask, 1)

        # Save the generated files out to their target splits
        out_img_name = f"aug_{idx:05d}.jpg"
        out_mask_name = f"aug_{idx:05d}.png"

        cv2.imwrite(os.path.join(BASE_OUTPUT_DIR, split_target, "images", out_img_name), img)
        cv2.imwrite(os.path.join(BASE_OUTPUT_DIR, split_target, "masks", out_mask_name), mask)
        
        success_counts[split_target] += 1

    print("\n✅ Verification Summary:")
    print(f" 📦 dataset/train/images/ now contains: {success_counts['train']} files.")
    print(f" 📦 dataset/val/images/ now contains: {success_counts['val']} files.")
    print(f" 📦 dataset/test/images/ now contains: {success_counts['test']} files.")