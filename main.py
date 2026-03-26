import os
import csv
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from src.model import CatDogCNN, train_model

class UserArchiveDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None):
        """Custom dataset loader for offline local folders."""
        self.root_dir = root_dir
        self.transform = transform
        self.annotations: list = []
        
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader) # Skip header ('image', 'labels')
            for row in reader:
                if len(row) == 2:
                    self.annotations.append(row)
                    
        print(f"Loaded dataset mapping with {len(self.annotations)} images listed.")

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        img_name, label = self.annotations[index]
        img_path = os.path.join(self.root_dir, img_name)
        
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            # Fail gracefully by providing a black image square if a file is missing
            image = Image.new('RGB', (64, 64), color=(0,0,0))
            
        y_label = torch.tensor([float(label)])
        
        if self.transform:
            image = self.transform(image)

        return (image, y_label)

def process_archive():
    """Builds the PyTorch transform pipelines and the optimized DataLoader."""
    # Resize all mixed images to 64x64 so the neural network can process the tensors mathematically
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    
    dataset = UserArchiveDataset(
        csv_file=os.path.join("archive", "cat_dog.csv"),
        root_dir=os.path.join("archive", "cat_dog"),
        transform=transform
    )
    
    # DataLoader manages RAM natively. It groups the 25,000 images into chunks of 64 instead of crashing the PC
    dataloader = DataLoader(dataset=dataset, batch_size=64, shuffle=True)
    return dataloader

def main():
    print("Welcome to Cat vs Dog CNN (Offline Archive Mode)!\n")
    
    # 1. Prepare data
    print("Initializing DataLoader for entire 25,000 image archive...")
    dataloader = process_archive()
    
    # 2. Setup the model
    model = CatDogCNN()
    criterion = nn.BCELoss() # Binary Cross Entropy
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("\nTraining CNN over the massive image dataset...")
    print("Because 25,000 images is massive on CPU, we are just running 1 Epoch. Depending on PC, this could take minutes.")
    
    final_loss = train_model(model, criterion, optimizer, dataloader, epochs=1)
    print(f"\nTraining completed! Final Loss of last batch: {final_loss:.6f}")
    
    print("\nSaving trained model to 'catdog_model.pth'...")
    torch.save(model.state_dict(), "catdog_model.pth")
    
    print("\nRandom Samples AFTER training (checking one batch):")
    model.eval()
    
    # Fetch a random batch from the dataloader to test with
    data_iterator = iter(dataloader)
    X, y = next(data_iterator)
    
    with torch.no_grad():
        final_preds = model(X)
    
    correct = 0
    total = len(y)
    for i in range(total):
        pred_val = final_preds[i].item()
        target_val = y[i].item()
        
        predicted_class = 1 if pred_val > 0.5 else 0
        status = "[CORRECT]" if predicted_class == int(target_val) else "[WRONG]"
        if predicted_class == target_val:
            correct += 1
            
        if i < 7: # Show 7 samples
            print(f"Target: {'Dog' if target_val==1 else 'Cat'} | Predicted Probe: {pred_val:.4f} -> Class {'Dog' if predicted_class==1 else 'Cat'} {status}")
            
    print(f"\nAccuracy over one random 64-image test batch: {(correct/total)*100:.1f}%")

if __name__ == "__main__":
    main()
