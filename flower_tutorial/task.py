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
from torchvision import datasets

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        #First fully connected layer maps flattened 128x3x3 features into 256 hidden units MNIST
        # MNIST: 28 -> 14 -> 7 -> 3
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        #Final fully connected layer maps 256 hidden units to 10 output class scores, same for MNIST
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # MNIST 28x28 -> 14x14
        x = self.pool(F.relu(self.conv2(x)))   # MNIST 14x14 -> 7x7
        x = self.pool(F.relu(self.conv3(x)))   # MNIST 7x7 -> 3x3
        # Flatten the feature maps into one vector per image before the fully connected layerc
        x = x.view(x.size(0), -1)
        # Apply the first fully connected layer followed by ReLU activation
        x = F.relu(self.fc1(x))
        return self.fc2(x)
    
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
    
#mnist_transform = Compose([
        #ToTensor(),
        #Normalize((0.1307,), (0.3081,))
    #])
fashion_transform = Compose([
    ToTensor(),
    Normalize((0.2860,), (0.3530,))
])


def create_non_iid_partitions(dataset, num_clients=5, shards_per_client=4, seed=25):
        labels = np.asarray(dataset.targets)

    # Sort sample indices according to their labels
        sorted_indices = np.argsort(labels)

        num_shards = num_clients * shards_per_client

    # Divide label-sorted data into shards
        shards = np.array_split(sorted_indices, num_shards)

        rng = np.random.default_rng(seed)

    # Randomize which shards each client receives
        shard_order = np.arange(num_shards)
        rng.shuffle(shard_order)

        client_indices = {}

        for client_id in range(num_clients):

            start = client_id * shards_per_client
            end = start + shards_per_client

            assigned_shards = shard_order[start:end]

            client_indices[client_id] = np.concatenate([
                shards[shard_id]
                for shard_id in assigned_shards
            ])

        return client_indices
    
class MNISTClientDataset(Dataset):

        def __init__(self, dataset, indices,poisoned=False,attack="label flip",poison_fraction=0.50,seed=25):
            self.dataset = dataset
            self.indices = np.asarray(indices)

            self.poisoned = poisoned
            self.attack = attack
            self.poison_fraction = poison_fraction
            self.seed = seed

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i):

            dataset_index = int(self.indices[i])

            image, label = self.dataset[dataset_index]

            # Only manipulate data belonging to the malicious client
            if self.poisoned:

                # Deterministic RNG so the same image receives
                # the same corruption every time it is loaded
                rng = np.random.default_rng(
                    self.seed + dataset_index
                )

            # Decide whether this particular sample is poisoned
                if rng.random() < self.poison_fraction:

                    if self.attack == "label flip":
                        label = (int(label) + 1) % 10

                        # part of data poison attack, missing couple more parts I think add those before you move on wit attack
                        """
                        generator = torch.Generator()
                        generator.manual_seed(
                            self.seed + dataset_index
                        )

                        # Create random raw pixel values in [0, 1]
                        noise = torch.rand(
                            image.shape,
                            generator=generator,
                            dtype=image.dtype
                        )
                        # normalize random noise same way as MNIST
                        noise = (noise - 0.1307) / 0.3081
                        # Apply the same MNIST normalization
                        image = (
                            
                        )
                        """


            return {
            "img": image,
            "label": int(label)
            }

def load_data(
        partition_id: int, 
        num_partitions: int,
        attack_active: bool = False,
        ):
    POISON_CLIENT_ID = 4

    is_poisoned = (
        partition_id == POISON_CLIENT_ID
        and attack_active
        )

    assert num_partitions == 5, "Expect exactly 5 MNIST clients"
    assert 0 <= partition_id < num_partitions

    mnist_transform = Compose([
        ToTensor(),
        Normalize((0.1307,), (0.3081,))
        ])

    # Official MNIST training set
    #train_base = datasets.MNIST(
        #root=DATA_DIR,
        #train=True,
        #download=True,
        #transform=mnist_transform
    #)

    # Official MNIST testing set
    #test_base = datasets.MNIST(
        #root=DATA_DIR,
        #train=False,
        #download=True,
        #transform=mnist_transform
    #)
    train_base = datasets.FashionMNIST(
        root=DATA_DIR,
        train=True,
        download=False,
        transform=fashion_transform
    )

    test_base = datasets.FashionMNIST(
        root=DATA_DIR,
        train=False,
        download=False,
        transform=fashion_transform
    )

    # Create non-IID partitions
    train_partitions = create_non_iid_partitions(
        train_base,
        num_clients=num_partitions,
        shards_per_client=4,
        seed=25
    )

    test_partitions = create_non_iid_partitions(
        test_base,
        num_clients=num_partitions,
        shards_per_client=4,
        seed=25
    )

    # Give this Flower client its portion of MNIST
    train_ds = MNISTClientDataset(
        train_base,
        train_partitions[partition_id],
        poisoned=is_poisoned,
        attack="label flip",
        poison_fraction=0.50,
        seed= 25
    )

    test_ds = MNISTClientDataset(
        test_base,
        test_partitions[partition_id]
    )

    trainloader = DataLoader(
        train_ds,
        batch_size=32,
        shuffle=True
    )

    testloader = DataLoader(
        test_ds,
        batch_size=32,
        shuffle=False
    )

    return trainloader, testloader

def train(net, trainloader, epochs, lr, device, verbose = True, loss_threshold=0.0005, min_epochs=5):
    net.to(device)  # move model to GPU if available
    # Create the cross-entropy loss function 
    criterion = torch.nn.CrossEntropyLoss().to(device)
    # Creates Adam optimizer
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    #total_loss = 0.0
    epoch_losses = []
    for epoch in range(epochs):
        running_loss = 0.0
        for batch in trainloader: # loops through training batches
            images = batch["img"].to(device) # moves image tensors from batch to device
            labels = batch["label"].to(device) # same for label ^^
            optimizer.zero_grad() # clears old gradients
            outputs = net(images)
            loss = criterion(outputs, labels) # runs forward pass and computes loss
            loss.backward() # computes gradients of loss (backpropagate)
            # Prevent unusually large gradients
            torch.nn.utils.clip_grad_norm_(
                net.parameters(),
                max_norm=1.0
            )
            optimizer.step() # update model paramters
            running_loss += loss.item() # add numeric loss value to running total
            #epoch_loss += loss.item()
            #total_loss += loss.item()

        avg_epoch_loss = running_loss / len(trainloader)
        epoch_losses.append(avg_epoch_loss)
        if verbose:
            print(
                f"Epoch {epoch + 1}/{epochs} "
                f"| Train Loss: {avg_epoch_loss:.4f}"
            )
        if (epoch + 1) >= min_epochs and avg_epoch_loss <= loss_threshold:
            print(
                f"Early stopping at epoch {epoch + 1} "
                f"| loss={avg_epoch_loss:.6f}"
            )
            break

    avg_trainloss = sum(epoch_losses) / len(epoch_losses)# computes average trainung loss
    return avg_trainloss, epoch_losses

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

