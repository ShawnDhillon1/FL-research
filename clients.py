import numpy as np
import pandas as pd
from pathlib import Path

import torch
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor


# -----------------------------
# Config
# -----------------------------
NUM_CLIENTS = 10

# These clients will have BOTH:
# 1. clean CSV
# 2. poisoned CSV
MALICIOUS_CLIENT_IDS = {2, 4}

BACKDOOR_FRACTION = 0.1
TARGET_LABEL = 0

OUT_DIR = Path("data")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Add backdoor trigger
# -----------------------------
def add_trigger(img: torch.Tensor) -> torch.Tensor:
    """
    Adds a small white square trigger to the bottom-right corner.
    """
    img = img.clone()
    img[:, 29:32, 29:32] = 1.0
    return img


# -----------------------------
# Load CIFAR-10
# -----------------------------
def load_cifar10():
    dataset = CIFAR10(
        root="cifar_data",
        train=True,
        download=True,
        transform=ToTensor(),
    )
    return dataset


# -----------------------------
# Split data across clients
# -----------------------------
def partition_indices(num_samples: int, num_clients: int):
    rng = np.random.default_rng(42)
    all_idx = np.arange(num_samples)
    rng.shuffle(all_idx)

    splits = np.array_split(all_idx, num_clients)
    return splits


# -----------------------------
# Convert client data to CSV dataframe
# -----------------------------
def client_to_dataframe(dataset, indices, make_malicious=False):
    num_pixels = 32 * 32 * 3
    pixel_cols = [f"pixel_{i:04d}" for i in range(num_pixels)]

    images_flat = []
    labels = []

    if make_malicious:
        rng = np.random.default_rng(123)
        num_poison = int(len(indices) * BACKDOOR_FRACTION)
        poison_idx = set(rng.choice(indices, size=num_poison, replace=False))
    else:
        poison_idx = set()

    for idx in indices:
        img, label = dataset[idx]

        if idx in poison_idx:
            img = add_trigger(img)
            label = TARGET_LABEL

        flat = img.numpy().reshape(-1)
        images_flat.append(flat)
        labels.append(label)

    X = np.stack(images_flat, axis=0)

    df = pd.DataFrame(X, columns=pixel_cols)
    df["label"] = np.array(labels, dtype=np.int64)

    return df


# -----------------------------
# Main
# -----------------------------
def main():
    dataset = load_cifar10()
    splits = partition_indices(len(dataset), NUM_CLIENTS)

    for client_id, idx_array in enumerate(splits):
        print(f"Building CLEAN CSV for client {client_id}")

        clean_df = client_to_dataframe(
            dataset,
            idx_array,
            make_malicious=False,
        )

        clean_path = OUT_DIR / f"client_{client_id}.csv"
        clean_df.to_csv(clean_path, index=False)

        print(f"Saved {clean_path}")

        if client_id in MALICIOUS_CLIENT_IDS:
            print(f"Building POISONED CSV for client {client_id}")

            poisoned_df = client_to_dataframe(
                dataset,
                idx_array,
                make_malicious=True,
            )

            poisoned_path = OUT_DIR / f"client_{client_id}_poisoned.csv"
            poisoned_df.to_csv(poisoned_path, index=False)

            print(f"Saved {poisoned_path}")

    print("Done. CSV files saved in:", OUT_DIR.resolve())


if __name__ == "__main__":
    main()