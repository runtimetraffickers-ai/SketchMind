# SketchMind services

Use the repository root for Vercel. Leave framework and build overrides unset.
The public studio serves the drawing interface and forwards only the seven API routes
below to private inference. Vercel supplies API_URL at request time.

From the repository root, prepare the exported models in PowerShell and run both services.

```powershell
.\web\prepare-models.ps1
vercel dev
```

Open the local URL printed by Vercel. Commit the five exported files in api/models
along with vercel.json, api and web. Repeat model preparation after each export.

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
