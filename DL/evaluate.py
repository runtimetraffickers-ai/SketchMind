import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import json

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

from DL.classifier import load_classifier
from DL.generator import load_generator
from DL.preprocessing import get_loaders
from DL.data import categories


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def plot_confusion_matrix(actual, predicted):

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=list(range(len(categories)))
    )

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=categories,
        yticklabels=categories
    )

    plt.xlabel("Predicted Categories")
    plt.ylabel("Actual Categories")

    plt.title("SketchMind Confusion Matrix")

    plt.tight_layout()

    plt.savefig("confusion_matrix.png")

    mlflow.log_artifact("confusion_matrix.png")

    plt.show()



def evaluate_classifier():

    model = load_classifier("classifier.pth", device)

    model.eval()

    train_loader, val_loader, test_loader = get_loaders(64)

    criterion = nn.CrossEntropyLoss()

    actual = []
    predicted = []

    total_loss = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            predictions = torch.argmax(outputs, dim=1)

            actual.extend(labels.cpu().tolist())

            predicted.extend(predictions.cpu().tolist())

            total_loss += loss.item() * len(images)

            total += len(images)

    test_loss = total_loss / total

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual, predicted,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        actual, predicted,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        actual, predicted,
        average="macro",
        zero_division=0
    )

    print("Test Images:", total)

    print("Test Loss:", round(test_loss, 4))

    print("Accuracy:", round(accuracy * 100, 2), "%")

    print("Precision:", round(precision * 100, 2), "%")

    print("Recall:", round(recall * 100, 2), "%")

    print("F1 Score:", round(f1 * 100, 2), "%")

    report = classification_report(
        actual,
        predicted,
        labels=list(range(len(categories))),
        target_names=categories,
        zero_division=0
    )

    print(report)

    with open("classification_report.txt", "w") as file:

        file.write(report)

    print("Logging evaluation results in MLflow")

    mlflow.set_experiment("SketchMind-classifier")

    with mlflow.start_run(run_name="Final Classifier Evaluation"):

        mlflow.log_param("model", "CNN")
        mlflow.log_param("test_images", total)
        mlflow.log_param("model_file", "classifier.pth")

        mlflow.log_param(
            "training_run_id",
            "b2ee11ce26cd46a3bb3c43b1341e3074"
        )

        mlflow.log_metric("test_loss", test_loss)

        mlflow.log_metric("test_accuracy", accuracy * 100)

        mlflow.log_metric("test_precision", precision * 100)

        mlflow.log_metric("test_recall", recall * 100)

        mlflow.log_metric("test_f1", f1 * 100)

        mlflow.log_artifact("classification_report.txt")

        plot_confusion_matrix(actual, predicted)

    print("Classifier evaluation completed")

if __name__ == "__main__":

    print("Using device:", device)

    evaluate_classifier()

