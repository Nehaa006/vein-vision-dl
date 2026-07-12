import os
import cv2

# We will read from your current hand folder, but save straight to your main seed folders
hand_source_dir = "data_preparation/hand_seeds_no_masks"
raw_seeds_dir = "data_preparation/raw_seeds"
mask_seeds_dir = "data_preparation/mask_seeds"

os.makedirs(raw_seeds_dir, exist_ok=True)
os.makedirs(mask_seeds_dir, exist_ok=True)

# Find all the 'user' files
hand_files = sorted([f for f in os.listdir(hand_source_dir) if f.startswith("user")])

print(f"Processing {len(hand_files)} back-of-hand images directly into your main seeds...")

for index, file_name in enumerate(hand_files, start=1):
    src_path = os.path.join(hand_source_dir, file_name)
    
    img = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
        
    img = cv2.resize(img, (256, 256))
    
    # Process veins
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    enhanced = clahe.apply(img)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    mask = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # Synchronized names directly into raw and mask seeds
    new_raw_name = f"hand_{index:03d}.jpg"
    new_mask_name = f"hand_{index:03d}.png"
    
    cv2.imwrite(os.path.join(raw_seeds_dir, new_raw_name), img)
    cv2.imwrite(os.path.join(mask_seeds_dir, new_mask_name), mask)

print("\nDone! Check your raw_seeds and mask_seeds folders now.")