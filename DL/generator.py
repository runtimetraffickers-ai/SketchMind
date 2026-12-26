import torch
import torch.nn as nn
import torch.nn.functional as F


class SketchGenerator(nn.Module):

    def __init__(self, hidden_size=256, latent_size=32):

        super().__init__()

        self.latent_size = latent_size

        # Encoder
        self.encoder = nn.Linear(784 + 8, hidden_size)

        self.mean = nn.Linear(hidden_size, latent_size)

        self.logvar = nn.Linear(hidden_size, latent_size)

        # Decoder
        self.decoder = nn.Linear(latent_size + 8, hidden_size)

        self.output = nn.Linear(hidden_size, 784)

        self.relu = nn.ReLU()

        self.sigmoid = nn.Sigmoid()


    def encode(self, images, labels):

        images = images.reshape(-1, 784)

        labels = F.one_hot(labels, num_classes=8).float()

        x = torch.cat((images, labels), dim=1)

        x = self.encoder(x)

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

        labels = F.one_hot(labels, num_classes=8).float()

        x = torch.cat((z, labels), dim=1)

        x = self.decoder(x)

        x = self.relu(x)

        x = self.output(x)

        x = self.sigmoid(x)

        x = x.reshape(-1, 1, 28, 28)

        return x


    def forward(self, images, labels):

        mean, logvar = self.encode(images, labels)

        z = self.reparameterize(mean, logvar)

        reconstructed = self.decode(z, labels)

        return reconstructed, mean, logvar


    def generate(self, labels):

        z = torch.randn(
            len(labels),
            self.latent_size,
            device=labels.device
        )

        generated = self.decode(z, labels)

        return generated


if __name__ == "__main__":

    model = SketchGenerator()

    print(model)

    images = torch.rand(64, 1, 28, 28)

    labels = torch.randint(0, 8, (64,))

    reconstructed, mean, logvar = model(images, labels)

    generated = model.generate(labels)

    print("Input shape:", images.shape)
    print("Mean shape:", mean.shape)
    print("Log variance shape:", logvar.shape)
    print("Reconstructed shape:", reconstructed.shape)
    print("Generated shape:", generated.shape)