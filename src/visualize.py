import os
# Fix for the OMP Error #15
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from model import SiameseUNet
import os
import cv2

def create_realistic_viz(epoch_no=10):
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    model = SiameseUNet(n_channels=3, n_classes=1).to(DEVICE)
    model.load_state_dict(torch.load(f"checkpoint_epoch_{epoch_no}.pth", map_location=DEVICE))
    model.eval()

    # Define paths
    test_path_a = r"../LEVIR CD/test/A"
    test_path_b = r"../LEVIR CD/test/B"
    sample_file = os.listdir(test_path_a)[15] # Pick a fresh sample

    # Load images
    img_a = Image.open(os.path.join(test_path_a, sample_file)).convert("RGB")
    img_b = Image.open(os.path.join(test_path_b, sample_file)).convert("RGB")
    
    # Preprocess
    img_b_np = np.array(img_b)
    input_a = torch.tensor(np.array(img_a).transpose(2,0,1)/255.0, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    input_b = torch.tensor(np.array(img_b).transpose(2,0,1)/255.0, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            output = model(input_a, input_b)
            pred_mask = torch.sigmoid(output).squeeze().cpu().numpy()

    # CREATE REALISTIC OVERLAY (Red highlight on changed areas)
    binary_mask = (pred_mask > 0.5).astype(np.uint8)
    overlay = img_b_np.copy()
    overlay[binary_mask == 1] = [255, 0, 0] # Highlight changes in RED
    blended = cv2.addWeighted(img_b_np, 0.7, overlay, 0.3, 0)

    # Plotting
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    axes[0].imshow(img_a)
    axes[0].set_title("Pre-Construction (Time 1)", fontsize=15)
    axes[1].imshow(img_b)
    axes[1].set_title("Post-Construction (Time 2)", fontsize=15)
    axes[2].imshow(blended)
    axes[2].set_title("AI-Detected Urban Growth (Overlay)", fontsize=15, color='red')
    
    for ax in axes: ax.axis('off')
    
    plt.suptitle(f"Satellite Urban Monitoring System - Epoch {epoch_no}", fontsize=20)
    plt.savefig(f"final_report_viz.png", bbox_inches='tight', dpi=300)
    print("✨ Realistic visualization saved as final_report_viz.png")
    plt.show()

if __name__ == "__main__":
    create_realistic_viz(epoch_no=10)