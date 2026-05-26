import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from unet_xray import UNetXRay

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNetXRay().to(device)
    
    # Simple simulated segmentation loader (Batch, channels=1, height=256, width=256)
    X = torch.randn(20, 1, 256, 256).to(device)
    y = torch.randint(0, 2, (20, 1, 256, 256)).float().to(device)
    
    loader = DataLoader(TensorDataset(X, y), batch_size=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    
    for epoch in range(1, 3):
        model.train()
        for data, targets in loader:
            optimizer.zero_grad()
            out = model(data)
            loss = criterion(out, targets)
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch}/2 - Dice/BCE Loss: {loss.item():.4f}")
        
    torch.save(model.state_dict(), "./unet_xray.pth")
    print("UNet segmentation model checkpointed.")

if __name__ == "__main__":
    train()