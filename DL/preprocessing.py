import numpy as np
from sklearn.model_selection import train_test_split
from DL.data import categories, selected_folder
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
def load_data():

    images = []
    labels = []

    for i in range(len(categories)):

        file_path = selected_folder / (categories[i] + ".npy")

        data = np.load(file_path)

        images.append(data)

        for j in range(len(data)):
            labels.append(i)

    images = np.concatenate(images)
    labels = np.array(labels)

    return images, labels


def normalize_data(images):

    images = images.astype("float32")

    images = images / 255.0

    images = images.reshape(-1, 1, 28, 28)

    return images


def split_data(images, labels):

    # Keep 70% for training
    X_train, X_temp, y_train, y_temp = train_test_split(
        images, labels,
        test_size=0.30,
        random_state=42,
        stratify=labels
    )

    # Divide remaining data equally
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test

class SketchDataset(Dataset):

    def __init__(self, images, labels):

        self.images = torch.tensor(images, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):

        return len(self.images)

    def __getitem__(self, index):

        image = self.images[index]
        label = self.labels[index]

        return image, label

def get_loaders(batch_size=64):

    images, labels = load_data()

    images = normalize_data(images)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(images, labels)

    train_dataset = SketchDataset(X_train, y_train)
    val_dataset = SketchDataset(X_val, y_val)
    test_dataset = SketchDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader, test_loader

def show_batch(train_loader):

    images, labels = next(iter(train_loader))

    plt.figure(figsize=(10, 8))

    for i in range(16):

        plt.subplot(4, 4, i + 1)

        image = images[i].squeeze()
        label = labels[i].item()

        plt.imshow(image, cmap="gray_r")
        plt.title(categories[label])
        plt.axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    train_loader, val_loader, test_loader = get_loaders()

    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Testing images:", len(test_loader.dataset))

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))

    for images, labels in train_loader:

        print("Image shape:", images.shape)
        print("Label shape:", labels.shape)

        print("Image type:", images.dtype)
        print("Label type:", labels.dtype)

        print("First 10 labels:", labels[:10])

        break

    show_batch(train_loader)