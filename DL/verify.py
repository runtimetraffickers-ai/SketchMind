import torch
import numpy as np
import onnxruntime as ort

from DL.classifier import load_classifier
from DL.generator import load_generator
from DL.preprocessing import get_loaders


# Compare PyTorch and ONNX outputs
def compare(name, pytorch_output, onnx_output):

    difference = np.max(
        np.abs(pytorch_output - onnx_output)
    )

    print(name)
    print("Maximum difference:", difference)

    if np.allclose(pytorch_output, onnx_output, atol=1e-5):

        print("Verification passed")

    else:

        print("Verification failed")

    print("-----------------------------")


def verify_models():

    classifier = load_classifier("classifier.pth")

    generator = load_generator("generator_trained.pth")

    classifier.eval()
    generator.eval()

    classifier_onnx = ort.InferenceSession(
        "public/models/classifier.onnx"
    )

    encoder_onnx = ort.InferenceSession(
        "public/models/encoder.onnx"
    )

    decoder_onnx = ort.InferenceSession(
        "public/models/decoder.onnx"
    )

    train_loader, val_loader, test_loader = get_loaders(64)

    images, labels = next(iter(val_loader))

    images_np = images.numpy().astype(np.float32)

    labels_np = labels.numpy().astype(np.int64)

    with torch.no_grad():

        # Check classifier
        output = classifier(images)

        onnx_output = classifier_onnx.run(
            None,
            {"images": images_np}
        )[0]

        compare(
            "Classifier",
            output.numpy(),
            onnx_output
        )

        # Check encoder
        mean, logvar = generator.encode(images, labels)

        onnx_mean, onnx_logvar = encoder_onnx.run(
            None,
            {
                "images": images_np,
                "labels": labels_np
            }
        )

        compare(
            "Encoder Mean",
            mean.numpy(),
            onnx_mean
        )

        compare(
            "Encoder Log Variance",
            logvar.numpy(),
            onnx_logvar
        )

        # Check decoder
        generated = generator.decode(mean, labels)

        onnx_generated = decoder_onnx.run(
            None,
            {
                "z": mean.numpy(),
                "labels": labels_np
            }
        )[0]

        compare(
            "Decoder",
            generated.numpy(),
            onnx_generated
        )

        # Check predicted categories
        torch_predictions = output.argmax(dim=1).numpy()

        onnx_predictions = np.argmax(onnx_output, axis=1)

        matching = np.mean(
            torch_predictions == onnx_predictions
        )

        print("Prediction agreement:", matching * 100, "%")


if __name__ == "__main__":

    verify_models()