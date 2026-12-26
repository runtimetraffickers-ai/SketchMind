import torch
import torch.nn as nn
import torch.optim as optim
import time
from DL.classifier import SketchClassifier
from DL.generator import SketchGenerator
from DL.preprocessing import get_loaders

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_classifier(model, train_loader, criterion, optimizer):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * len(images)

        predictions = torch.argmax(outputs, dim=1)

        correct += (predictions == labels).sum().item()

        total += len(labels)

    avg_loss = total_loss / total
    accuracy = (correct / total) * 100

    return avg_loss, accuracy


def validate_classifier(model, val_loader, criterion):

    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * len(images)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()

            total += len(labels)

    avg_loss = total_loss / total
    accuracy = (correct / total) * 100

    return avg_loss, accuracy
def generator_loss(reconstructed, images, mean, logvar, beta=1.0):

    criterion = nn.BCELoss(reduction="sum")

    reconstruction_loss = criterion(reconstructed, images)

    kl_loss = -0.5 * torch.sum(
        1 + logvar - mean.pow(2) - logvar.exp()
    )

    total_loss = reconstruction_loss + beta * kl_loss

    return total_loss / len(images)

def train_generator(model, train_loader, optimizer, beta=1.0):

    model.train()

    total_loss = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        reconstructed, mean, logvar = model(images, labels)

        loss = generator_loss(
            reconstructed, images, mean, logvar, beta
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * len(images)

        total += len(images)

    return total_loss / total


def validate_generator(model, val_loader, beta=1.0):

    model.eval()

    total_loss = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            reconstructed, mean, logvar = model(images, labels)

            loss = generator_loss(
                reconstructed, images, mean, logvar, beta
            )

            total_loss += loss.item() * len(images)

            total += len(images)

    return total_loss / total
if __name__ == "__main__":

    torch.manual_seed(42)

    print("Using device:", device)

    train_loader, val_loader, test_loader = get_loaders(64)

    model = SketchGenerator(
        hidden_size=256,
        latent_size=32
    )

    model.load_state_dict(
        torch.load(
            "generator_conv.pth",
            map_location=device,
            weights_only=True
        )
    )

    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 25

    beta = 1.0

    best_loss = validate_generator(model, val_loader, beta)

    torch.save(model.state_dict(), "generator_best.pth")

    for epoch in range(5, epochs):

        start = time.time()

        train_loss = train_generator(
            model, train_loader, optimizer, beta
        )

        val_loss = validate_generator(
            model, val_loader, beta
        )

        end = time.time()

        print("Epoch:", epoch + 1)
        print("Training Loss:", round(train_loss, 4))
        print("Validation Loss:", round(val_loss, 4))
        print("Time:", round(end - start, 2), "seconds")

        if val_loss < best_loss:

            best_loss = val_loss

            torch.save(
                model.state_dict(),
                "generator_best.pth"
            )

            print("Best model saved")

        print("------------------------------")