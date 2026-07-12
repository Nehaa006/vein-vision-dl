import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms

# Define Paths
TRAIN_IMG_DIR = "dataset/train/images"
TRAIN_MASK_DIR = "dataset/train/masks"
VAL_IMG_DIR = "dataset/val/images"
VAL_MASK_DIR = "dataset/val/masks"

# Configuration
NUM_EPOCHS = 50
BATCH_SIZE = 8
LEARNING_RATE = 2e-4
MODEL_SAVE_PATH = "best_model.pth"

class VeinDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_name = self.images[index]
        img_path = os.path.join(self.image_dir, img_name)
        mask_name = os.path.splitext(img_name)[0] + '.png'
        mask_path = os.path.join(self.mask_dir, mask_name)

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        mask = (mask > 0.5).float()
        return image, mask

# Double Convolution Block helper
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

# Rugged U-Net Architecture with proper Skip Connections
class ProperUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        
        # Encoder (Downsampling)
        self.down1 = DoubleConv(3, 32)
        self.down2 = DoubleConv(32, 64)
        self.down3 = DoubleConv(64, 128)
        
        # Decoder (Upsampling + Concatenation)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv_up2 = DoubleConv(128, 64)  # 64 (from up) + 64 (skip connection)
        
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv_up1 = DoubleConv(64, 32)   # 32 (from up) + 32 (skip connection)
        
        self.final_conv = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        # Encoder paths with saved features for skip connections
        x1 = self.down1(x)
        p1 = self.pool(x1)
        
        x2 = self.down2(p1)
        p2 = self.pool(x2)
        
        # Bottleneck
        b = self.down3(p2)
        
        # Decoder paths with skip connection linking
        u2 = self.up2(b)
        merge2 = torch.cat([u2, x2], dim=1)
        d2 = self.conv_up2(merge2)
        
        u1 = self.up1(d2)
        merge1 = torch.cat([u1, x1], dim=1)
        d1 = self.conv_up1(merge1)
        
        return self.final_conv(d1)

# Combined Loss Function to handle heavy black backgrounds
class DiceBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        
    def forward(self, pred, target, smooth=1e-6):
        bce_loss = self.bce(pred, target)
        
        pred_sigmoid = torch.sigmoid(pred)
        intersection = (pred_sigmoid * target).sum()
        dice_loss = 1 - ((2.0 * intersection + smooth) / (pred_sigmoid.sum() + target.sum() + smooth))
        
        return bce_loss + dice_loss

def calculate_iou(outputs, masks):
    preds = (torch.sigmoid(outputs) > 0.5).float()
    intersection = (preds * masks).sum()
    union = preds.sum() + masks.sum() - intersection
    if union == 0:
        return 1.0 if masks.sum() == 0 else 0.0
    return (intersection / union).item()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Initializing Proper Training Engine on: {device}")

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    train_dataset = VeinDataset(TRAIN_IMG_DIR, TRAIN_MASK_DIR, transform=transform)
    val_dataset = VeinDataset(VAL_IMG_DIR, VAL_MASK_DIR, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = ProperUNet().to(device)
    criterion = DiceBCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_iou = -1.0
    print(f"🎬 Starting robust training loop for {NUM_EPOCHS} epochs...\n")
    
    for epoch in range(NUM_EPOCHS):
        model.train()
        running_train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            running_train_loss += loss.item()
            
        avg_train_loss = running_train_loss / len(train_loader)

        model.eval()
        running_val_loss = 0.0
        total_iou = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, masks)
                
                running_val_loss += loss.item()
                total_iou += calculate_iou(outputs, masks)

        avg_val_loss = running_val_loss / len(val_loader)
        avg_iou = total_iou / len(val_loader)
        
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] -> Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val IoU: {avg_iou:.4f}")

        # Save model based on IoU improvement, not just basic loss drop
        if avg_iou > best_val_iou:
            best_val_iou = avg_iou
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"    ⭐ Saved new best weights to '{MODEL_SAVE_PATH}' (Best Val IoU: {best_val_iou:.4f})")
            
    print(f"\n✅ Training complete! Max validation IoU achieved: {best_val_iou:.4f}")

if __name__ == "__main__":
    main()