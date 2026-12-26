import numpy as np
import requests
from pathlib import Path
from tqdm import tqdm

categories = [
    "cat", "dog", "airplane", "car", "house",
    "flower", "fish", "tree"
]

base_url = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"

root = Path(__file__).resolve().parent.parent
raw_folder = root / "data" / "raw"
selected_folder = root / "data" / "selected"

raw_folder.mkdir(parents=True, exist_ok=True)
selected_folder.mkdir(parents=True, exist_ok=True)


def download_data():
    for category in categories:

        file_path = raw_folder / f"{category}.npy"

        if file_path.exists():
            print(f"{category} already downloaded")
            continue

        url = base_url + category + ".npy"

        print(f"Downloading {category}...")

        temp_path = file_path.with_suffix(".part")

        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()

            total = int(response.headers.get("content-length", 0))

            with open(temp_path, "wb") as file:
                with tqdm(total=total, unit="B", unit_scale=True) as progress:
                    for chunk in response.iter_content(chunk_size=8192):
                        file.write(chunk)
                        progress.update(len(chunk))

        temp_path.replace(file_path)

    print("All datasets downloaded successfully!")


def select_data():

    np.random.seed(42)

    for category in categories:

        file_path = raw_folder / (category + ".npy")

        data = np.load(file_path)

        print(category, data.shape)

        indices = np.random.choice(len(data), 5000, replace=False)

        selected_data = data[indices]

        save_path = selected_folder / (category + ".npy")

        np.save(save_path, selected_data)

        print(category, "selected:", selected_data.shape)
if __name__ == "__main__":
    download_data()
    select_data()