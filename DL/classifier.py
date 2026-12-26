import torch
import torch.nn as nn


class SketchClassifier(nn.Module):

    def __init__(self, hidden_size=64, dropout=0.3):

        super().__init__()

        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)

        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)

        self.relu = nn.ReLU()

        self.pool = nn.MaxPool2d(2, 2)

        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(32 * 7 * 7, hidden_size)

        self.dropout = nn.Dropout(dropout)

        self.fc2 = nn.Linear(hidden_size, 8)


    def forward(self, x):

        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.flatten(x)

        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)

        return x


if __name__ == "__main__":

    model = SketchClassifier()

    print(model)

    images = torch.rand(64, 1, 28, 28)

    output = model(images)

    print("Input shape:", images.shape)
    print("Output shape:", output.shape)

    predictions = torch.argmax(output, dim=1)

    print("Predictions:", predictions[:10])