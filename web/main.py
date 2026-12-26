"""SketchMind inference API. No PyTorch or training data needed."""
import base64
import binascii
import json
import logging
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

app = FastAPI(title="SketchMind", version="1.0")
root = Path(__file__).resolve().parent
public = root / "public"
models = root / "models"
if not models.is_dir():
    models = root.parent / "public" / "models"

sessions = {}
lock = Lock()
log = logging.getLogger("uvicorn.error")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(public / "index.html")


@app.get("/style.css", include_in_schema=False)
def styles():
    return FileResponse(public / "style.css")


@app.get("/studio.js", include_in_schema=False)
def script():
    return FileResponse(public / "studio.js")


def load_models():
    # Reuse the three sessions while this server process stays alive.
    with lock:
        if sessions:
            return sessions

        names = ["classifier", "encoder", "decoder"]
        files = [name + ".onnx" for name in names] + ["classifier.json", "generator.json"]
        missing = [name for name in files if not (models / name).is_file()]
        if missing:
            raise HTTPException(503, "Missing model files: " + ", ".join(missing))

        try:
            classifier = json.loads((models / "classifier.json").read_text(encoding="utf-8"))
            generator = json.loads((models / "generator.json").read_text(encoding="utf-8"))
            labels = classifier["categories"]
            if not labels or labels != generator["categories"]:
                raise ValueError("Mismatched labels")

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            loaded = {}
            for name in names:
                loaded[name] = ort.InferenceSession(
                    str(models / (name + ".onnx")), sess_options=options,
                    providers=["CPUExecutionProvider"]
                )

            size = int(generator["latent_size"])
            if loaded["decoder"].get_inputs()[0].shape[-1] != size:
                raise ValueError("Wrong decoder size")
            if loaded["encoder"].get_outputs()[0].shape[-1] != size:
                raise ValueError("Wrong encoder size")
            if loaded["classifier"].get_outputs()[0].shape[-1] != len(labels):
                raise ValueError("Wrong classifier size")

            loaded.update(categories=labels, latent_size=size)
            sessions.update(loaded)
        except Exception as error:
            log.exception("Could not load SketchMind models")
            raise HTTPException(503, "Model files are incompatible. Copy all five exports together.") from error

    return sessions


class Drawing(BaseModel):
    image: str = Field(max_length=2_700_000)


class Settings(BaseModel):
    category: str = Field(min_length=1, max_length=50)
    count: int = Field(default=4, ge=1, le=12)
    creativity: float = Field(default=0.8, ge=0, le=1)


class Edit(Drawing, Settings):
    creativity: float = Field(default=0.3, ge=0, le=1)


class Blend(Edit):
    image2: str = Field(max_length=2_700_000)
    count: int = Field(default=6, ge=2, le=12)


def prepare(data):
    # Match DL.generator.prepare_canvas: dark strokes on white or transparent paper.
    try:
        content = data.split(",", 1)[-1]
        raw = base64.b64decode(content, validate=True)
        if len(raw) > 2_000_000:
            raise HTTPException(413, "Use a drawing smaller than 2 MB.")
        with Image.open(BytesIO(raw), formats=["PNG", "JPEG"]) as source:
            if source.width * source.height > 4_000_000:
                raise HTTPException(413, "Use a drawing under four megapixels.")
            canvas = source.convert("RGBA")
    except (ValueError, binascii.Error, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(422, "Please send a valid PNG or JPEG.") from error

    white = Image.new("RGBA", canvas.size, "white")
    ink = ImageOps.invert(Image.alpha_composite(white, canvas).convert("L"))
    box = ink.point(lambda p: 255 if p > 30 else 0).getbbox()
    if not box:
        raise HTTPException(422, "Add a few dark strokes before continuing.")

    crop = ImageOps.contain(ink.crop(box), (26, 26), Image.Resampling.LANCZOS)
    output = Image.new("L", (28, 28), 0)
    output.paste(crop, ((28 - crop.width) // 2, (28 - crop.height) // 2))
    return np.asarray(output, dtype=np.float32).reshape(1, 1, 28, 28) / 255.0


def labels_for(model, category, count=1):
    if category not in model["categories"]:
        raise HTTPException(422, "Choose one of the available categories.")
    index = model["categories"].index(category)
    return np.full(count, index, dtype=np.int64)


def encode(model, data, category):
    inputs = {"images": prepare(data), "labels": labels_for(model, category)}
    return model["encoder"].run(["mean"], inputs)[0]


def render(model, category, vectors):
    inputs = {"z": vectors.astype(np.float32), "labels": labels_for(model, category, len(vectors))}
    drawings = model["decoder"].run(["drawings"], inputs)[0]
    images = []
    for drawing in drawings:
        pixels = np.rint((1 - np.clip(drawing[0], 0, 1)) * 255).astype(np.uint8)
        image = Image.fromarray(pixels)
        image = image.resize((512, 512), Image.Resampling.BICUBIC)
        data = BytesIO()
        image.save(data, "PNG")
        images.append("data:image/png;base64," + base64.b64encode(data.getvalue()).decode())
    return {"category": category, "images": images}


@app.get("/api/health")
def health():
    model = load_models()
    return {"status": "ready", "categories": model["categories"], "latent_size": model["latent_size"]}


@app.get("/api/categories")
def categories():
    return {"categories": load_models()["categories"]}


@app.post("/api/predict")
def predict(request: Drawing):
    model = load_models()
    scores = model["classifier"].run(["logits"], {"images": prepare(request.image)})[0][0]
    probabilities = np.exp(scores - scores.max())
    probabilities /= probabilities.sum()
    top = []
    for index in np.argsort(-probabilities)[:3]:
        top.append({"category": model["categories"][index],
                    "confidence": round(float(probabilities[index]) * 100, 2)})
    return {**top[0], "top_three": top}


@app.post("/api/generate")
def generate(request: Settings):
    model = load_models()
    noise = np.random.default_rng().standard_normal((request.count, model["latent_size"]))
    return render(model, request.category, noise * request.creativity)


@app.post("/api/reconstruct")
def reconstruct(request: Edit):
    model = load_models()
    mean = encode(model, request.image, request.category)
    return render(model, request.category, mean)


@app.post("/api/variations")
def variations(request: Edit):
    model = load_models()
    mean = encode(model, request.image, request.category)
    noise = np.random.default_rng().standard_normal((request.count, model["latent_size"]))
    return render(model, request.category, mean + noise * request.creativity)


@app.post("/api/interpolate")
def interpolate(request: Blend):
    model = load_models()
    first = encode(model, request.image, request.category)
    second = encode(model, request.image2, request.category)
    alpha = np.linspace(0, 1, request.count).reshape(-1, 1)
    return render(model, request.category, (1 - alpha) * first + alpha * second)
