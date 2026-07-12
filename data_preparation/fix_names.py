import os
import shutil

raw_dir = "data_preparation/raw_seeds"
hand_backups_dir = "data_preparation/hand_seeds_no_masks"

# Create a safe backup folder for the back-of-the-hand images
os.makedirs(hand_backups_dir, exist_ok=True)

# Get all files inside raw_seeds
all_files = os.listdir(raw_dir)

moved_count = 0
kept_count = 0

for file_name in all_files:
    # If the file doesn't start with 'forearm_', it belongs to the hand dataset
    if not file_name.startswith("forearm_"):
        src_path = os.path.join(raw_dir, file_name)
        dst_path = os.path.join(hand_backups_dir, file_name)
        
        # Move it out of the training loop
        shutil.move(src_path, dst_path)
        moved_count += 1
    else:
        kept_count += 1

print(f"Clean up complete!")
print(f"Moved {moved_count} back-of-the-hand images to '{hand_backups_dir}' (Saved for later).")
print(f"Left {kept_count} matching forearm images inside '{raw_dir}'.")