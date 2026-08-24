import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
#import torch.optim.adam
from torch.utils.data import Dataset
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        #First fully connected layer maps flattened 128x4x4 features into 256 hidden units
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        #Final fully connected layer maps 256 hidden units to 10 output class scores
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # 32x32 -> 16x16
        x = self.pool(F.relu(self.conv2(x)))   # 16x16 -> 8x8
        x = self.pool(F.relu(self.conv3(x)))   # 8x8 -> 4x4
        # Flatten the feature maps into one vector per image before the fully connected layerc
        x = x.view(x.size(0), -1)
        # Apply the first fully connected layer followed by ReLU activation
        x = F.relu(self.fc1(x))
        return self.fc2(x)


class CsvImageDataset(Dataset):
    """
    Dataset that reads a CSV with columns:
      pixel_0000, pixel_0001, ..., pixel_3071, label
    and returns {"img": tensor(3,32,32), "label": int}.
    """
    # Load one client's CSV file and split it into either training or testing data
    def __init__(self, csv_path: str, train: bool, split_ratio: float = 0.8, seed: int = 42):
        super().__init__()
        df = pd.read_csv(str(csv_path))
        #print(f"\n{csv_path}")
        #print(df["label"].value_counts().sort_index())

        # Shuffle indices and split into train/test for this client
        rng = np.random.default_rng(seed)
        idx = np.arange(len(df))
        # Randomly shiffle data
        rng.shuffle(idx)
        # Computes where to split data
        split = int(len(df) * split_ratio)
        # Chooses either training or test
        if train:
            idx = idx[:split]
        else:
            idx = idx[split:]
        # Labels
        self.labels = df.loc[idx, "label"].astype(np.int64).to_numpy()
        # Pixels (N, 3, 32, 32)
        num_pixels = 32 * 32 * 3
        pixel_cols = [f"pixel_{i:04d}" for i in range(num_pixels)]
        X = df.loc[idx, pixel_cols].to_numpy(dtype=np.float32)  # shape (N, 3072)
        self.images = X.reshape(-1, 3, 32, 32)  # (N, 3, 32, 32)
    def __len__(self):
        return self.images.shape[0] # Return total number of images in dataset
    # Return one image and label sample from the dataset at index i
    def __getitem__(self, i):
        # Convert one image from a NumPy array into a PyTorch tensor
        img = torch.from_numpy(self.images[i])  # (3,32,32), float32
        # If CSV pixels are in [0,1], this maps to approx [-1,1], like my Normalize
        img = (img - 0.5) / 0.5
        label = int(self.labels[i])
        # Return the image tensor and label in dictionary form
        return {"img": img, "label": label}
  
# Base directory of this file 
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

CSV_PATHS = {
    0: DATA_DIR / "client_0.csv",
    1: DATA_DIR / "client_1.csv",
    2: DATA_DIR / "client_2.csv",
    3: DATA_DIR / "client_3.csv",
    4: DATA_DIR / "client_4_poisoned.csv",
    #5: DATA_DIR / "client_5.csv",
    #6: DATA_DIR / "client_6.csv",
    #7: DATA_DIR / "client_7.csv",
    #8: DATA_DIR / "client_8.csv",
    #9: DATA_DIR / "client_9.csv",

}
def load_data(partition_id: int, num_partitions: int):
    """
    Load data for one client from CSV.
    """
    assert num_partitions == len(CSV_PATHS) == 5, "Expect exactly 10 CSV clients"
    assert partition_id in CSV_PATHS, f"Unknown partition_id: {partition_id}"
    # Looks up requested CSV
    csv_path = CSV_PATHS[partition_id]

    # Creates training dataset
    train_ds = CsvImageDataset(csv_path, train=True,  split_ratio=0.8, seed=42)
    # Creates testing dataset
    test_ds  = CsvImageDataset(csv_path, train=False, split_ratio=0.8, seed=42)
    
    # Create a training DataLoader that batches 32 samples at a time and shuffles them
    trainloader = DataLoader(train_ds, batch_size=32, shuffle=True)
    # Same as training
    testloader  = DataLoader(test_ds, batch_size=32, shuffle=False)
    # Returns both loaders
    return trainloader, testloader

def train(net, trainloader, epochs, lr, device):
    net.to(device)  # move model to GPU if available
    # Create the cross-entropy loss function 
    criterion = torch.nn.CrossEntropyLoss().to(device)
    # Creates Adam optimizer
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    running_loss = 0.0
    for _ in range(epochs):
        for batch in trainloader: # loops through training batches
            images = batch["img"].to(device) # moves image tensors from batch to device
            labels = batch["label"].to(device) # same for label ^^
            optimizer.zero_grad() # clears old gradients
            loss = criterion(net(images), labels) # runs forward pass and computes loss
            loss.backward() # computes gradients of loss (backpropagate)
            optimizer.step() # update model paramters
            running_loss += loss.item() # add numeric loss value to running total
    avg_trainloss = running_loss / len(trainloader) # computes average trainung loss
    return avg_trainloss

def test(net, testloader, device):
    net.to(device)
    net.eval() # puts model in evaluation mode
    # create the loss function and sum losses across all test samples
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    # initialize counters for correct predictions and total loss
    correct, loss = 0, 0.0
    # total number of test samples
    total=0

    # Disable gradient tracking because gradients are not needed during evaluation
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            outputs = net(images) # run model test images
            loss += criterion(outputs, labels).item() # compute batch loss and add to its total loss
            preds = torch.max(outputs.data, 1)[1] # finds predicted class index for each example
            correct += (preds == labels).sum().item() # corrects how many predictions are correct
            total += labels.size(0)# add the number of examples in this batch to the total sample count
    accuracy = correct / total # computes final accuracy
    loss = loss / total # converts total summed loss into average loss per sample
    return loss, accuracy
