import torch
import torch.nn as nn
import torch.nn.functional as F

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

class SiameseUNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=1):
        super(SiameseUNet, self).__init__()
        
        # Encoder (Shared between Image A and Image B)
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = nn.MaxPool2d(2)
        self.conv1 = DoubleConv(64, 128)
        self.down2 = nn.MaxPool2d(2)
        self.conv2 = DoubleConv(128, 256)
        
        # Decoder
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        # We concatenate features from A and B, so input channels are doubled
        self.conv_up1 = DoubleConv(256 + 128 + 128, 128) 
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up2 = DoubleConv(128 + 64 + 64, 64)
        
        self.outc = nn.Conv2d(64, n_classes, 1)

    def forward(self, x1, x2):
        # Image A (x1) through Encoder
        x1_1 = self.inc(x1)
        x1_2 = self.conv1(self.down1(x1_1))
        x1_3 = self.conv2(self.down2(x1_2))
        
        # Image B (x2) through SAME Encoder
        x2_1 = self.inc(x2)
        x2_2 = self.conv1(self.down1(x2_1))
        x2_3 = self.conv2(self.down2(x2_2))
        
        # --- Feature Fusion (Absolute Difference) ---
        diff3 = torch.abs(x1_3 - x2_3)
        
        # Decoder path with skip connections from BOTH A and B
        x = self.up1(diff3)
        x = torch.cat([x, x1_2, x2_2], dim=1)
        x = self.conv_up1(x)
        
        x = self.up2(x)
        x = torch.cat([x, x1_1, x2_1], dim=1)
        x = self.conv_up2(x)
        
        logits = self.outc(x)
        return logits

# Test the architecture
if __name__ == "__main__":
    model = SiameseUNet()
    x1 = torch.randn(1, 3, 256, 256)
    x2 = torch.randn(1, 3, 256, 256)
    y = model(x1, x2)
    print(f"Output shape: {y.shape}") # Should be [1, 1, 256, 256]