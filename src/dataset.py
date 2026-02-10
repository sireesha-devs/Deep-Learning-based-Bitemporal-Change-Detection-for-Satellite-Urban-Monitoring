import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import numpy as np

class SiameseDataset(Dataset):
    def __init__(self, root_dir, subset="train", transform=None):
        self.root_dir = os.path.join(root_dir, subset)
        self.transform = transform
        
        # Paths for A, B, and Label
        self.dir_a = os.path.join(self.root_dir, 'A')
        self.dir_b = os.path.join(self.root_dir, 'B')
        self.dir_label = os.path.join(self.root_dir, 'label')
        
        self.file_names = sorted(os.listdir(self.dir_a))

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        name = self.file_names[idx]
        
        # Load Images A and B
        img_a = Image.open(os.path.join(self.dir_a, name)).convert("RGB")
        img_b = Image.open(os.path.join(self.dir_b, name)).convert("RGB")
        
        # Load Mask (Change is usually 255 in labels, convert to 1)
        mask = Image.open(os.path.join(self.dir_label, name)).convert("L")
        mask = np.array(mask)
        mask = (mask > 0).astype(np.float32) # Binary: 0 or 1
        
        if self.transform:
            # Note: For Change Detection, Image A and B must undergo the EXACT same transform
            # We'll handle this in the training script
            pass

        # Simple conversion for now
        img_a = torch.from_numpy(np.array(img_a)).permute(2,0,1).float() / 255.0
        img_b = torch.from_numpy(np.array(img_b)).permute(2,0,1).float() / 255.0
        mask = torch.from_numpy(mask).unsqueeze(0)

        return img_a, img_b, mask