# SketchMind · Drawing studio

Extract this folder into the existing SketchMind project. Keep DL, public/models and the training environment where they are. This web app uses the exported models directly. No training data, model weights or JavaScript package installation is included.

## Local launch

Run these commands in PowerShell from the SketchMind project root with your existing virtual environment activated.

```powershell
python -m pip install -r web/requirements.txt
python -m uvicorn main:app --app-dir web --port 8000
```

Open [the studio](http://127.0.0.1:8000) or [the API explorer](http://127.0.0.1:8000/docs). The browser connects automatically. Opening index.html directly cannot run inference.

## Deploy the web directory

Copy the exports into the deployment directory from the SketchMind root.

```powershell
.\web\prepare-models.ps1
```

The script copies classifier.onnx, encoder.onnx, decoder.onnx, classifier.json and generator.json from public/models to web/models. It replaces earlier copies in web/models. Repeat this after any new export. Local inference prefers web/models if present and otherwise uses public/models.

Commit the web directory including the copied model files. Set the Vercel project Root Directory to web, choose FastAPI and leave the install, build and output overrides empty. The app uses main.py and serves static assets at the root. Keep the training requirements.txt outside web. The deployment includes ONNX Runtime for CPU inference. No MLflow server is needed for inference.

## API

All POST endpoints accept JSON. Send black drawings on white or transparent backgrounds as base64 PNG or JPEG data URLs. The client scales uploads to the canvas. Direct API requests allow images up to 2 MB and four million pixels per input. Counts range from 1 to 12, or 2 to 12 for blend. Creativity ranges from 0 to 1. Category names come from the exported metadata.

| Route | Input | Result |
| --- | --- | --- |
| GET /api/health | None | Model readiness, categories and latent size |
| GET /api/categories | None | Ordered labels |
| POST /api/predict | image | Category, confidence percentage and top_three |
| POST /api/generate | category, count, creativity | Generated PNGs |
| POST /api/reconstruct | image, category | One reconstruction |
| POST /api/variations | image, category, count, creativity | Variations around the encoded mean |
| POST /api/interpolate | image, image2, category, count | Same-category sequence with reconstructed endpoints |

Drawing responses contain category and images, an array of PNG data URLs. Output images are displayed at 512 × 512 from the model's 28 × 28 pixels. The larger display does not add detail. Recognition confidence is a softmax score among eight known categories. It does not measure overall test accuracy.

## Studio

The starting cat is hand-coded example artwork. The first pen stroke replaces it. Recognition runs when you pause. Generate uses just the chosen category. Select a generated image to put it on the canvas. Use the A and B controls in Blend to draw two inputs. The History panel holds up to 32 results in memory until the tab reloads. The server does not write drawings to disk.

This package was prepared without running the application or deployment.
