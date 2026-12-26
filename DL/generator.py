
import base64
from io import BytesIO
from pathlib import Path

import torch
import torch.nn as nn


categories = ["cat", "dog", "airplane", "car", "house", "flower", "fish", "tree"]
root = Path(__file__).resolve().parent.parent
default_weights = root / "generator_v3.pth"


class SketchGenerator(nn.Module):

    def __init__(self, hidden_size=256, latent_size=32, embedding_size=32):
        super().__init__()

        self.latent_size = latent_size
        self.embedding = nn.Embedding(len(categories), embedding_size)

        # The encoder reduces 28 x 28 to 14 x 14 and then 7 x 7.
        self.conv1 = nn.Conv2d(1, 32, 4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 4, stride=2, padding=1)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 7 * 7 + embedding_size, hidden_size)
        self.mean = nn.Linear(hidden_size, latent_size)
        self.logvar = nn.Linear(hidden_size, latent_size)

        # The decoder gets the category at both linear layers.
        self.fc2 = nn.Linear(latent_size + embedding_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size + embedding_size, 64 * 7 * 7)
        self.deconv1 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)
        self.deconv2 = nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def encode(self, images, labels):
        x = self.relu(self.conv1(images))
        x = self.relu(self.conv2(x))
        x = self.flatten(x)

        category = self.embedding(labels)
        x = torch.cat((x, category), dim=1)
        x = self.relu(self.fc1(x))

        return self.mean(x), self.logvar(x)

    def reparameterize(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        noise = torch.randn_like(std)
        return mean + std * noise

    def decode(self, z, labels):
        category = self.embedding(labels)

        x = torch.cat((z, category), dim=1)
        x = self.relu(self.fc2(x))

        x = torch.cat((x, category), dim=1)
        x = self.relu(self.fc3(x))
        x = x.reshape(-1, 64, 7, 7)

        x = self.relu(self.deconv1(x))
        return self.sigmoid(self.deconv2(x))

    def forward(self, images, labels):
        mean, logvar = self.encode(images, labels)
        z = self.reparameterize(mean, logvar)
        reconstructed = self.decode(z, labels)
        return reconstructed, mean, logvar

    def generate(self, labels, creativity=0.8):
        noise = torch.randn(len(labels), self.latent_size, device=labels.device)
        return self.decode(noise * creativity, labels)

    def reconstruct(self, images, labels):
        # The mean gives the same reconstruction on every click.
        mean, _ = self.encode(images, labels)
        return self.decode(mean, labels)

    def variations(self, image, label, count=5, creativity=0.3):
        mean, _ = self.encode(image, label)
        z = mean.repeat(count, 1)
        z = z + torch.randn_like(z) * creativity
        return self.decode(z, label.repeat(count))

    def interpolate(self, image1, image2, label, steps=6):
        if steps < 2:
            raise ValueError("Use at least two steps.")

        mean1, _ = self.encode(image1, label)
        mean2, _ = self.encode(image2, label)
        vectors = []

        for i in range(steps):
            alpha = i / (steps - 1)
            z = (1 - alpha) * mean1 + alpha * mean2
            vectors.append(z)

        return self.decode(torch.cat(vectors, dim=0), label.repeat(steps))


def load_generator(path=default_weights, device="cpu"):
    """Load once when the backend starts. Expects a V3 state_dict."""
    weights = torch.load(path, map_location="cpu", weights_only=True)

    # Optuna may have changed these three sizes.
    hidden_size = weights["fc1.weight"].shape[0]
    latent_size = weights["mean.weight"].shape[0]
    embedding_size = weights["embedding.weight"].shape[1]

    model = SketchGenerator(hidden_size, latent_size, embedding_size)
    model.load_state_dict(weights)
    model.to(device)
    model.eval()
    return model


def prepare_canvas(image_bytes):
    """Convert black strokes on a white or transparent canvas to Quick Draw format."""
    import numpy as np
    from PIL import Image, ImageOps, UnidentifiedImageError

    if not image_bytes or len(image_bytes) > 2_000_000:
        raise ValueError("Provide a PNG or JPEG up to 2 MB.")

    try:
        with Image.open(BytesIO(image_bytes), formats=["PNG", "JPEG"]) as source:
            if source.width * source.height > 4_000_000:
                raise ValueError("Use a canvas up to 4 million pixels.")
            canvas = source.convert("RGBA")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise ValueError("The drawing could not be read.") from error

    white = Image.new("RGBA", canvas.size, "white")
    canvas = Image.alpha_composite(white, canvas)
    ink = ImageOps.invert(canvas.convert("L"))

    # Trim white margins and center the drawing without stretching it.
    box = ink.point(lambda pixel: 255 if pixel > 30 else 0).getbbox()
    if box is None:
        raise ValueError("Draw something on the canvas first.")

    drawing = ImageOps.contain(ink.crop(box), (26, 26), Image.Resampling.LANCZOS)
    result = Image.new("L", (28, 28), 0)
    left = (28 - drawing.width) // 2
    top = (28 - drawing.height) // 2
    result.paste(drawing, (left, top))

    pixels = np.array(result, dtype="float32") / 255.0
    return torch.from_numpy(pixels).reshape(1, 1, 28, 28)


def to_png_url(image):
    """Return a PNG data URL that can be assigned directly to an HTML image src."""
    from PIL import Image

    pixels = image.detach().cpu().reshape(28, 28).clamp(0, 1)
    pixels = ((1 - pixels) * 255).round().byte().numpy()
    picture = Image.fromarray(pixels)
    buffer = BytesIO()
    picture.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


@torch.no_grad()
def make_sketches(model, action, category, image1=None, image2=None,
                  count=5, creativity=None):
    """Pass uploaded image bytes from FastAPI. For interpolation, count means steps."""
    category = category.strip().lower()
    if category not in categories:
        raise ValueError("Choose one of these categories: " + ", ".join(categories))

    if action not in ["generate", "reconstruct", "variations", "interpolate"]:
        raise ValueError("Unknown drawing action.")

    if type(count) is not int or not 1 <= count <= 16:
        raise ValueError("Count must be an integer from 1 to 16.")

    if creativity is None:
        creativity = 0.3 if action == "variations" else 0.8
    if not 0 <= creativity <= 1:
        raise ValueError("Creativity must be between 0 and 1.")

    device = model.embedding.weight.device
    label = torch.tensor([categories.index(category)], device=device)
    model.eval()

    if action == "generate":
        drawings = model.generate(label.repeat(count), creativity)
    else:
        first = prepare_canvas(image1).to(device)

        if action == "reconstruct":
            drawings = model.reconstruct(first, label)
        elif action == "variations":
            drawings = model.variations(first, label, count, creativity)
        else:
            second = prepare_canvas(image2).to(device)
            drawings = model.interpolate(first, second, label, steps=count)

    images = []
    for drawing in drawings:
        images.append(to_png_url(drawing))

    return {"action": action, "category": category, "images": images}


# Export only the two parts needed for prediction. The app controls random noise.
class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, labels):
        return self.model.encode(images, labels)


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, z, labels):
        return self.model.decode(z, labels)


def export_onnx(model, folder=root / "public" / "models"):
    import json

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    device = model.embedding.weight.device
    labels = torch.zeros(2, dtype=torch.long, device=device)
    images = torch.zeros(2, 1, 28, 28, device=device)
    z = torch.zeros(2, model.latent_size, device=device)

    torch.onnx.export(
        Encoder(model).eval(), (images, labels), str(folder / "encoder.onnx"),
        input_names=["images", "labels"], output_names=["mean", "logvar"],
        dynamic_axes={"images": {0: "batch"}, "labels": {0: "batch"},
                      "mean": {0: "batch"}, "logvar": {0: "batch"}},
        opset_version=17, dynamo=False
    )

    torch.onnx.export(
        Decoder(model).eval(), (z, labels), str(folder / "decoder.onnx"),
        input_names=["z", "labels"], output_names=["drawings"],
        dynamic_axes={"z": {0: "batch"}, "labels": {0: "batch"},
                      "drawings": {0: "batch"}},
        opset_version=17, dynamo=False
    )

    settings = {"categories": categories, "latent_size": model.latent_size,
                "image_size": 28, "background": 0, "ink": 1}
    with open(folder / "generator.json", "w", encoding="utf-8") as file:
        json.dump(settings, file, indent=2)
    print("Exported generator to", folder)


@torch.no_grad()
def preview(model, mode="generate", creativity=None):
    import matplotlib.pyplot as plt

    model.eval()
    device = model.embedding.weight.device

    if mode in ["compare", "variations", "interpolate"]:
        from DL.preprocessing import get_loaders
        from DL.data import categories as training_categories

        if list(training_categories) != categories:
            raise ValueError("The label order differs from DL/data.py.")
        _, val_loader, _ = get_loaders()
        dataset = val_loader.dataset

    if creativity is None:
        creativity = 0.3 if mode == "variations" else 0.8

    columns = {"generate": 5, "check": 5, "compare": 3,
               "variations": 6, "interpolate": 8}
    fig, axes = plt.subplots(len(categories), columns[mode], figsize=(12, 12))
    fixed_noise = torch.randn(5, model.latent_size, device=device)

    for i, name in enumerate(categories):
        label = torch.tensor([i], device=device)
        titles = ["1", "2", "3", "4", "5"]

        if mode == "generate":
            pictures = model.generate(label.repeat(5), creativity)
        elif mode == "check":
            pictures = model.decode(fixed_noise * creativity, label.repeat(5))
        else:
            indices = (dataset.labels == i).nonzero().flatten()
            first = dataset[indices[0].item()][0].unsqueeze(0).to(device)

            if mode == "compare":
                rebuilt = model.reconstruct(first, label)
                sample = model.generate(label, creativity)
                pictures = torch.cat((first, rebuilt, sample))
                titles = ["Original", "Reconstructed", "Generated"]
            elif mode == "variations":
                samples = model.variations(first, label, 5, creativity)
                pictures = torch.cat((first, samples))
                titles = ["Original"] + titles
            else:
                second = dataset[indices[1].item()][0].unsqueeze(0).to(device)
                steps = model.interpolate(first, second, label)
                pictures = torch.cat((first, steps, second))
                titles = ["Start", "0%", "20%", "40%", "60%", "80%", "100%", "End"]

        for j, picture in enumerate(pictures):
            ax = axes[i, j]
            ax.imshow(picture[0].cpu(), cmap="gray_r", vmin=0, vmax=1)
            ax.axis("off")
            if i == 0:
                ax.set_title(titles[j])
            if j == 0:
                ax.text(-0.12, 0.5, name, transform=ax.transAxes, ha="right")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preview or export the SketchMind V3 generator")
    parser.add_argument("mode", nargs="?", default="generate",
                        choices=["generate", "check", "compare", "variations", "interpolate", "export"])
    parser.add_argument("--weights", type=Path, default=default_weights)
    parser.add_argument("--creativity", type=float)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.creativity is not None and not 0 <= args.creativity <= 1:
        parser.error("Creativity must be between 0 and 1.")

    model = load_generator(args.weights)
    torch.manual_seed(args.seed)

    if args.mode == "export":
        export_onnx(model)
    else:
        preview(model, args.mode, args.creativity)
