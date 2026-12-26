import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import json

from skimage.metrics import structural_similarity
import numpy as np
import argparse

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
def evaluate_generator(model, loader):

    model.eval()

    total_mse = 0
    total_mae = 0
    total_ssim = 0

    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            reconstructed = model.reconstruct(images, labels)

            mse = torch.mean((images - reconstructed) ** 2)

            mae = torch.mean(torch.abs(images - reconstructed))

            total_mse += mse.item() * len(images)

            total_mae += mae.item() * len(images)

            original = images.cpu().numpy()

            generated = reconstructed.cpu().numpy()

            for i in range(len(images)):

                score = structural_similarity(
                    original[i][0],
                    generated[i][0],
                    data_range=1.0
                )

                total_ssim += score

            total += len(images)

    mse = total_mse / total
    mae = total_mae / total
    ssim = total_ssim / total

    print("Total Images:", total)
    print("MSE:", round(mse, 6))
    print("MAE:", round(mae, 6))
    print("SSIM:", round(ssim, 6))

    return mse, mae, ssim


def compare_generators(model1, model2, loader):

    model1.eval()
    model2.eval()

    plt.figure(figsize=(9, 16))

    with torch.no_grad():

        for i in range(len(categories)):

            index = (loader.dataset.labels == i).nonzero()[0].item()

            image, label = loader.dataset[index]

            image = image.unsqueeze(0).to(device)

            label = label.unsqueeze(0).to(device)

            original_model = model1.reconstruct(image, label)

            optimized_model = model2.reconstruct(image, label)

            plt.subplot(8, 3, i * 3 + 1)

            plt.imshow(
                image.cpu().squeeze(),
                cmap="gray_r",
                vmin=0,
                vmax=1
            )

            plt.title("Original " + categories[i])
            plt.axis("off")

            plt.subplot(8, 3, i * 3 + 2)

            plt.imshow(
                original_model.cpu().squeeze(),
                cmap="gray_r",
                vmin=0,
                vmax=1
            )

            plt.title("V3 Generator")
            plt.axis("off")

            plt.subplot(8, 3, i * 3 + 3)

            plt.imshow(
                optimized_model.cpu().squeeze(),
                cmap="gray_r",
                vmin=0,
                vmax=1
            )

            plt.title("Optuna Generator")
            plt.axis("off")

    plt.tight_layout()

    plt.savefig("generator_comparison.png")

    mlflow.log_artifact("generator_comparison.png")

    plt.show()


def generator_results():

    train_loader, val_loader, test_loader = get_loaders(64)

    model1 = load_generator("generator_v3.pth", device)

    model2 = load_generator("generator_trained.pth", device)

    print("Original V3 Generator")

    mse1, mae1, ssim1 = evaluate_generator(
        model1, val_loader
    )

    print("-------------------------------")

    print("Optuna Optimized Generator")

    mse2, mae2, ssim2 = evaluate_generator(
        model2, val_loader
    )

    mlflow.set_experiment("SketchMind-generator")

    with mlflow.start_run(run_name="Generator Comparison"):

        mlflow.log_metric("v3_val_mse", mse1)
        mlflow.log_metric("v3_val_mae", mae1)
        mlflow.log_metric("v3_val_ssim", ssim1)

        mlflow.log_metric("optimized_val_mse", mse2)
        mlflow.log_metric("optimized_val_mae", mae2)
        mlflow.log_metric("optimized_val_ssim", ssim2)

        compare_generators(model1, model2, val_loader)

        # Select the model with better structural similarity
        if ssim2 > ssim1:

            best_model = model2
            best_file = "generator_trained.pth"

        else:

            best_model = model1
            best_file = "generator_v3.pth"

        print("-------------------------------")
        print("Selected Model:", best_file)

        mlflow.log_param("selected_model", best_file)

        print("Final Test Evaluation")

        mse, mae, ssim = evaluate_generator(
            best_model, test_loader
        )

        mlflow.log_metric("test_mse", mse)
        mlflow.log_metric("test_mae", mae)
        mlflow.log_metric("test_ssim", ssim)

        results = {
            "selected_model": best_file,
            "test_mse": mse,
            "test_mae": mae,
            "test_ssim": ssim
        }

        with open("generator_results.json", "w") as file:

            json.dump(results, file, indent=4)

        mlflow.log_artifact("generator_results.json")

    print("Generator evaluation completed")
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "model",
        choices=["classifier", "generator"]
    )

    args = parser.parse_args()

    print("Using device:", device)

    if args.model == "classifier":

        evaluate_classifier()

    else:

        generator_results()

