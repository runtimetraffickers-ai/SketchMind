import torch
import torch.nn as nn
import torch.nn.functional as F
from DL.preprocessing import get_loaders
import matplotlib.pyplot as plt
from DL.data import categories

class SketchGenerator(nn.Module):

    def __init__(self, hidden_size=256, latent_size=32, embedding_size=32):

        super().__init__()

        self.latent_size = latent_size

        # Learn a representation for each category
        self.embedding = nn.Embedding(8, embedding_size)

        # Encoder
        self.conv1 = nn.Conv2d(1, 32, 4, stride=2, padding=1)

        self.conv2 = nn.Conv2d(32, 64, 4, stride=2, padding=1)

        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(3136 + embedding_size, hidden_size)

        self.mean = nn.Linear(hidden_size, latent_size)

        self.logvar = nn.Linear(hidden_size, latent_size)

        # Decoder
        self.fc2 = nn.Linear(latent_size + embedding_size, hidden_size)

        self.fc3 = nn.Linear(hidden_size + embedding_size, 3136)

        self.deconv1 = nn.ConvTranspose2d(
            64, 32, 4, stride=2, padding=1
        )

        self.deconv2 = nn.ConvTranspose2d(
            32, 1, 4, stride=2, padding=1
        )

        self.relu = nn.ReLU()

        self.sigmoid = nn.Sigmoid()


    def encode(self, images, labels):

        x = self.conv1(images)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.relu(x)

        x = self.flatten(x)

        category = self.embedding(labels)

        x = torch.cat((x, category), dim=1)

        x = self.fc1(x)
        x = self.relu(x)

        mean = self.mean(x)

        logvar = self.logvar(x)

        return mean, logvar


    def reparameterize(self, mean, logvar):

        std = torch.exp(0.5 * logvar)

        noise = torch.randn_like(std)

        z = mean + std * noise

        return z


    def decode(self, z, labels):

        category = self.embedding(labels)

        x = torch.cat((z, category), dim=1)

        x = self.fc2(x)
        x = self.relu(x)

        # Provide category information again
        x = torch.cat((x, category), dim=1)

        x = self.fc3(x)
        x = self.relu(x)

        x = x.reshape(-1, 64, 7, 7)

        x = self.deconv1(x)
        x = self.relu(x)

        x = self.deconv2(x)
        x = self.sigmoid(x)

        return x


    def forward(self, images, labels):

        mean, logvar = self.encode(images, labels)

        z = self.reparameterize(mean, logvar)

        reconstructed = self.decode(z, labels)

        return reconstructed, mean, logvar


    def generate(self, labels, creativity=0.8):

        z = torch.randn(
            len(labels),
            self.latent_size,
            device=labels.device
        )

        z = z * creativity

        generated = self.decode(z, labels)

        return generated


def show_generated(model):

    model.eval()

    plt.figure(figsize=(10, 12))

    with torch.no_grad():

        for i in range(len(categories)):

            labels = torch.tensor([i, i, i, i, i])

            generated = model.generate(labels)

            for j in range(5):

                plt.subplot(8, 5, i * 5 + j + 1)

                image = generated[j].squeeze()

                plt.imshow(image, cmap="gray_r", vmin=0, vmax=1)

                plt.title(categories[i])

                plt.axis("off")

    plt.tight_layout()
    plt.show()


def compare_sketches(model, val_loader):

    model.eval()

    plt.figure(figsize=(8, 16))

    with torch.no_grad():

        for i in range(len(categories)):

            index = (val_loader.dataset.labels == i).nonzero()[0].item()

            image, label = val_loader.dataset[index]

            image = image.unsqueeze(0)
            label = label.unsqueeze(0)

            mean, logvar = model.encode(image, label)

            reconstructed = model.decode(mean, label)

            generated = model.generate(label)

            plt.subplot(8, 3, i * 3 + 1)
            plt.imshow(image.squeeze(), cmap="gray_r", vmin=0, vmax=1)
            plt.title("Original " + categories[i])
            plt.axis("off")

            plt.subplot(8, 3, i * 3 + 2)
            plt.imshow(reconstructed.squeeze(), cmap="gray_r", vmin=0, vmax=1)
            plt.title("Reconstructed")
            plt.axis("off")

            plt.subplot(8, 3, i * 3 + 3)
            plt.imshow(generated.squeeze(), cmap="gray_r", vmin=0, vmax=1)
            plt.title("Generated")
            plt.axis("off")

    plt.tight_layout()
    plt.show()

def check_categories(model):

    model.eval()

    torch.manual_seed(42)

    noise = torch.randn(5, model.latent_size) * 0.2
    plt.figure(figsize=(10, 12))

    with torch.no_grad():

        for i in range(len(categories)):

            labels = torch.full((5,), i, dtype=torch.long)

            generated = model.decode(noise, labels)

            for j in range(5):

                plt.subplot(8, 5, i * 5 + j + 1)

                image = generated[j].squeeze()

                plt.imshow(image, cmap="gray_r", vmin=0, vmax=1)

                plt.title(categories[i])

                plt.axis("off")

    plt.tight_layout()
    plt.show()
if __name__ == "__main__":

    model = SketchGenerator()

    model.load_state_dict(
        torch.load(
            "generator_v3.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    print("V3 model loaded successfully")

    torch.manual_seed(42)

    show_generated(model)