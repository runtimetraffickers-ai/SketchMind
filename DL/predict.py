import torch
import mlflow
import mlflow.pytorch
import argparse

from DL.generator import prepare_canvas, categories


def predict(image_path):

    mlflow.set_tracking_uri("http://127.0.0.1:5000")

    run_id = "b2ee11ce26cd46a3bb3c43b1341e3074"

    model_uri = "runs:/" + run_id + "/model"

    print("Loading model from MLflow...")

    model = mlflow.pytorch.load_model(model_uri)

    print("Model loaded successfully")

    with open(image_path, "rb") as file:

        image_bytes = file.read()

    image = prepare_canvas(image_bytes)

    with torch.no_grad():

        output = model(image)

        probabilities = torch.softmax(output, dim=1)

        values, indices = torch.topk(probabilities[0], 3)

    print("Prediction Results")

    for i in range(3):

        index = indices[i].item()

        confidence = values[i].item() * 100

        print(categories[index], round(confidence, 2), "%")

    print("Predicted Category:", categories[indices[0].item()])


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--image", required=True)

    args = parser.parse_args()

    predict(args.image)