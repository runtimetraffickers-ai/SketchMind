"""SketchMind CNN. From the project root, run python -m DL.classifier."""

import json
from pathlib import Path

import torch
import torch.nn as nn

# The classifier and generator must read the canvas in the same way.
from DL.generator import categories, prepare_canvas


root = Path(__file__).resolve().parent.parent
default_weights = root / "classifier.pth"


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
        self.fc2 = nn.Linear(hidden_size, len(categories))

    def forward(self, x):
        # The first block reduces 28 x 28 to 14 x 14.
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        # The second block reduces 14 x 14 to 7 x 7.
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)

        # CrossEntropyLoss expects raw scores during training.
        return self.fc2(x)


def load_classifier(path=default_weights, device="cpu"):
    """Load a saved state_dict once when the backend starts."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"No classifier weights found at {path}. "
            "Save the trained CNN with torch.save(model.state_dict(), 'classifier.pth') "
            "or provide a different weights path."
        )

    weights = torch.load(path, map_location="cpu", weights_only=True)
    hidden_size = weights["fc1.weight"].shape[0]
    model = SketchClassifier(hidden_size=hidden_size)
    model.load_state_dict(weights)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_sketch(model, image_bytes):
    """Accept a PNG or JPEG and return JSON-ready percentages from 0 to 100."""
    model.eval()
    device = model.fc1.weight.device
    image = prepare_canvas(image_bytes).to(device)

    scores = model(image)
    probabilities = torch.softmax(scores, dim=1)
    values, indices = torch.topk(probabilities[0], 3)

    top_three = []
    for i in range(3):
        index = indices[i].item()
        percent = round(values[i].item() * 100, 2)
        top_three.append({
            "category": categories[index],
            "confidence": percent
        })

    return {
        "category": top_three[0]["category"],
        "confidence": top_three[0]["confidence"],
        "top_three": top_three
    }


def export_onnx(model, folder=root / "public" / "models"):
    """Export raw scores. Apply softmax once in the app after inference."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    device = model.fc1.weight.device
    example = torch.zeros(2, 1, 28, 28, device=device)

    torch.onnx.export(
        model,
        example,
        str(folder / "classifier.onnx"),
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False
    )

    settings = {
        "categories": categories,
        "image_size": 28,
        "background": 0,
        "ink": 1,
        "input_layout": "NCHW",
        "output": "logits"
    }
    with open(folder / "classifier.json", "w", encoding="utf-8") as file:
        json.dump(settings, file, indent=2)

    print("Saved classifier.onnx and classifier.json in", folder)


def check_shapes():
    # These random inputs only check the network dimensions.
    model = SketchClassifier()
    model.eval()
    images = torch.rand(64, 1, 28, 28)
    with torch.no_grad():
        scores = model(images)

    print("Input shape:", images.shape)
    print("Output shape:", scores.shape)
    print("Shape check only. Trained weights were not loaded.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check, run or export the SketchMind CNN")
    parser.add_argument("mode", nargs="?", default="check",
                        choices=["check", "predict", "export"])
    parser.add_argument("--image", type=Path)
    parser.add_argument("--weights", type=Path, default=default_weights)
    args = parser.parse_args()

    if args.mode == "check":
        check_shapes()
    else:
        if args.mode == "predict" and args.image is None:
            parser.error("Provide a drawing with --image drawing.png")

        try:
            model = load_classifier(args.weights)
            if args.mode == "export":
                export_onnx(model)
            else:
                result = predict_sketch(model, args.image.read_bytes())
                print(json.dumps(result, indent=2))
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            parser.error(str(error))
