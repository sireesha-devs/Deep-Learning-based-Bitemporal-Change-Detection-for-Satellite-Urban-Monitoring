import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import SiameseDataset  
from model import SiameseUNet      
from tqdm import tqdm               

def train_model():
    # 1. Hyperparameters
    LEARNING_RATE = 1e-4
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    BATCH_SIZE = 1          
    ACCUMULATION_STEPS = 4  
    NUM_EPOCHS = 10
    DATA_DIR = r"../LEVIR CD" 

    # 2. Initialize
    torch.cuda.empty_cache() 
    model = SiameseUNet(n_channels=3, n_classes=1).to(DEVICE)
    
    # FIX: Use WithLogitsLoss for Mixed Precision safety
    criterion = nn.BCEWithLogitsLoss() 
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # NEW SYNTAX: Use torch.amp instead of torch.cuda.amp
    scaler = torch.amp.GradScaler('cuda')

    # 3. Load Data
    train_ds = SiameseDataset(root_dir=DATA_DIR, subset="train")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_ds = SiameseDataset(root_dir=DATA_DIR, subset="val")
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    print(f"🚀 Training started on {DEVICE}...")

    for epoch in range(NUM_EPOCHS):
        model.train()
        loop = tqdm(train_loader)
        epoch_loss = 0
        optimizer.zero_grad() 

        for batch_idx, (img_a, img_b, mask) in enumerate(loop):
            img_a, img_b, mask = img_a.to(DEVICE), img_b.to(DEVICE), mask.to(DEVICE)

            # NEW SYNTAX: Safe Mixed Precision
            with torch.amp.autocast('cuda'):
                predictions = model(img_a, img_b)
                loss = criterion(predictions, mask)
                loss = loss / ACCUMULATION_STEPS 

            scaler.scale(loss).backward()

            if (batch_idx + 1) % ACCUMULATION_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss += loss.item() * ACCUMULATION_STEPS
            loop.set_description(f"Epoch [{epoch+1}/{NUM_EPOCHS}]")
            loop.set_postfix(loss=loss.item() * ACCUMULATION_STEPS)

        # 4. Validation Loop
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for img_a, img_b, mask in val_loader:
                img_a, img_b, mask = img_a.to(DEVICE), img_b.to(DEVICE), mask.to(DEVICE)
                with torch.amp.autocast('cuda'):
                    preds = model(img_a, img_b)
                    v_loss = criterion(preds, mask)
                val_loss += v_loss.item()
        
        print(f"✅ Epoch {epoch+1} Summary: Train Loss: {epoch_loss/len(train_loader):.4f}, Val Loss: {val_loss/len(val_loader):.4f}")
        torch.save(model.state_dict(), f"checkpoint_epoch_{epoch+1}.pth")
        torch.cuda.empty_cache() 

if __name__ == "__main__":
    train_model()