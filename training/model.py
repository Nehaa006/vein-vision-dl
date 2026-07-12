import torch
import torch.nn as nn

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

# The U-Net Architecture that secured your 83.64% Dice Score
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