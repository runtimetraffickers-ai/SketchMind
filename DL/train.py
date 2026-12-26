import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import mlflow
import mlflow.pytorch
import time
import argparse

from DL.classifier import SketchClassifier
from DL.generator import SketchGenerator
from DL.preprocessing import get_loaders


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Train the classifier for one epoch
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


# Check classifier performance on validation data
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


# Calculate reconstruction and KL loss
def generator_loss(reconstructed, images, mean, logvar, beta=1.0):

    criterion = nn.BCELoss(reduction="sum")

    reconstruction_loss = criterion(reconstructed, images)

    kl_loss = -0.5 * torch.sum(
        1 + logvar - mean.pow(2) - logvar.exp()
    )

    total_loss = reconstruction_loss + beta * kl_loss

    return total_loss / len(images)


# Train the generator for one epoch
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


# Check generator performance
def validate_generator(model, val_loader, beta=1.0):

    model.eval()

    total_loss = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            mean, logvar = model.encode(images, labels)

            reconstructed = model.decode(mean, labels)

            loss = generator_loss(
                reconstructed, images, mean, logvar, beta
            )

            total_loss += loss.item() * len(images)

            total += len(images)

    return total_loss / total


# Save training and validation loss graph
def plot_loss(train_losses, val_losses):

    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))

    plt.plot(epochs, train_losses, label="Training Loss")

    plt.plot(epochs, val_losses, label="Validation Loss")

    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")

    plt.legend()
    plt.grid()

    plt.tight_layout()

    mlflow.log_figure(plt.gcf(), "loss_curve.png")

    plt.close()


# Save the trained model in MLflow
def log_model(model, model_type):

    model = model.cpu()
    model.eval()

    images = np.zeros((2, 1, 28, 28), dtype=np.float32)

    if model_type == "classifier":

        mlflow.pytorch.log_model(
            model,
            name="model",
            input_example=images,
            serialization_format="pt2"
        )

    else:

        from mlflow.models import ModelSignature
        from mlflow.types import Schema, TensorSpec

        labels = np.array([0, 1], dtype=np.int64)

        signature = ModelSignature(
            inputs=Schema([
                TensorSpec(
                    np.dtype("float32"),
                    (-1, 1, 28, 28),
                    "images"
                ),
                TensorSpec(
                    np.dtype("int64"),
                    (-1,),
                    "labels"
                )
            ])
        )

        mlflow.pytorch.log_model(
            model,
            name="model",
            input_example=[images, labels],
            signature=signature,
            serialization_format="pt2"
        )


# Main training function
def train(model_type, epochs=10, batch_size=64,
          lr=0.001, hidden_size=None, dropout=0.3,
          latent_size=32, embedding_size=32,
          beta=1.0, patience=5, trial=None):

    torch.manual_seed(42)

    print("Using device:", device)

    train_loader, val_loader, test_loader = get_loaders(batch_size)

    if model_type == "classifier":

        if hidden_size is None:
            hidden_size = 64

        model = SketchClassifier(
            hidden_size=hidden_size,
            dropout=dropout
        )

        criterion = nn.CrossEntropyLoss()

        filename = "classifier.pth"

        mlflow.set_experiment("SketchMind-classifier")

    else:

        if hidden_size is None:
            hidden_size = 256

        model = SketchGenerator(
            hidden_size=hidden_size,
            latent_size=latent_size,
            embedding_size=embedding_size
        )

        filename = "generator_trained.pth"

        mlflow.set_experiment("SketchMind-generator")

    model = model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_loss = float("inf")

    best_epoch = 0

    counter = 0

    train_losses = []
    val_losses = []

    with mlflow.start_run() as run:

        print("Run ID:", run.info.run_id)

        # Save experiment parameters
        mlflow.log_param("model", model_type)
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("learning_rate", lr)
        mlflow.log_param("hidden_size", hidden_size)
        mlflow.log_param("optimizer", "Adam")
        mlflow.log_param("patience", patience)
        mlflow.log_param("device", str(device))
        mlflow.log_param("seed", 42)

        if model_type == "classifier":

            mlflow.log_param("dropout", dropout)

        else:

            mlflow.log_param("latent_size", latent_size)
            mlflow.log_param("embedding_size", embedding_size)
            mlflow.log_param("beta", beta)

        if trial is not None:

            mlflow.log_param("trial_number", trial.number)

            filename = "trial_" + run.info.run_id + ".pth"

        for epoch in range(epochs):

            start = time.time()

            if model_type == "classifier":

                train_loss, train_acc = train_classifier(
                    model, train_loader, criterion, optimizer
                )

                val_loss, val_acc = validate_classifier(
                    model, val_loader, criterion
                )

                score = val_loss

                mlflow.log_metric(
                    "train_accuracy", train_acc, step=epoch + 1
                )

                mlflow.log_metric(
                    "val_accuracy", val_acc, step=epoch + 1
                )

            else:

                train_loss = train_generator(
                    model, train_loader, optimizer, beta
                )

                val_loss = validate_generator(
                    model, val_loader, beta
                )

                # Keep the same scoring formula across Optuna trials
                score = val_loss

                if beta != 1.0:

                    score = validate_generator(
                        model, val_loader, 1.0
                    )

            end = time.time()

            train_losses.append(train_loss)
            val_losses.append(val_loss)

            # Save metrics for every epoch
            mlflow.log_metric(
                "train_loss", train_loss, step=epoch + 1
            )

            mlflow.log_metric(
                "val_loss", val_loss, step=epoch + 1
            )

            mlflow.log_metric(
                "val_score", score, step=epoch + 1
            )

            mlflow.log_metric(
                "epoch_time", end - start, step=epoch + 1
            )

            print("Epoch:", epoch + 1)

            print("Training Loss:", round(train_loss, 4))

            print("Validation Loss:", round(val_loss, 4))

            if model_type == "classifier":

                print("Training Accuracy:", round(train_acc, 2), "%")

                print("Validation Accuracy:", round(val_acc, 2), "%")

            print("Time:", round(end - start, 2), "seconds")

            # Save the best model
            if score < best_loss:

                best_loss = score

                best_epoch = epoch + 1

                counter = 0

                torch.save(model.state_dict(), filename)

                print("Best model saved")

            else:

                counter += 1

            # Allow Optuna to stop weak trials
            if trial is not None:

                trial.report(score, epoch + 1)

                if trial.should_prune():

                    import optuna

                    mlflow.set_tag("pruned", "yes")

                    plot_loss(train_losses, val_losses)

                    raise optuna.TrialPruned()

            # Stop if validation performance stops improving
            if counter >= patience:

                print("Early stopping")

                break

            print("--------------------------------")

        mlflow.log_metric("best_validation_score", best_loss)

        mlflow.log_metric("best_epoch", best_epoch)

        plot_loss(train_losses, val_losses)

        mlflow.log_artifact(filename)

        # Load the best weights before logging the final model
        model.load_state_dict(
            torch.load(
                filename,
                map_location=device,
                weights_only=True
            )
        )

        if trial is None:

            log_model(model, model_type)

        print("Training completed")

        print("Best epoch:", best_epoch)

        print("Best validation score:", round(best_loss, 4))

        print("Model saved as:", filename)

        print("MLflow run ID:", run.info.run_id)

    return best_loss


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "model",
        choices=["classifier", "generator"]
    )

    parser.add_argument("--epochs", type=int)

    parser.add_argument("--batch_size", type=int, default=64)

    parser.add_argument("--lr", type=float, default=0.001)

    parser.add_argument("--patience", type=int, default=5)

    args = parser.parse_args()

    if args.epochs is None:

        if args.model == "classifier":
            args.epochs = 10

        else:
            args.epochs = 25

    train(
        model_type=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience
    )