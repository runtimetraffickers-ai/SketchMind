# SketchMind

[Open SketchMind](https://sketchmind-ten.vercel.app/) to draw, recognize and generate sketches across eight categories. Draw an object and click **Recognize sketch**, or choose **Generate** and select a category.

## Run locally

Install Python 3.12, Git and Node.js with npm. The trained ONNX models are included, so you can skip training.

Run these commands in Windows PowerShell.

```powershell
git clone https://github.com/runtimetraffickers-ai/SketchMind.git
cd SketchMind
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r web/requirements.txt -r api/requirements.txt
npx.cmd vercel dev
```

Follow the Vercel prompts and open the local URL printed in the terminal. Wait for **Online** before drawing.

## Test results

Both models were evaluated on 6,000 held-out Google Quick, Draw! sketches, with 750 per category.

| Model | Metric | Result |
|---|---|---:|
| CNN classifier | Accuracy | **≈ 89%** |
| CNN classifier | Macro F1 | 0.90 |
| CVAE generator | Structural similarity (SSIM) | 0.7931 |
| CVAE generator | Mean squared error (MSE) | 0.0257 |
| CVAE generator | Mean absolute error (MAE) | 0.0754 |

The classifier performed best on houses (0.97 F1) and struggled most with dogs (0.76 F1). The generator scores measure how closely it reconstructed existing drawings.

[Classification report](classification_report.txt) · [Generator results](generator_results.json)
