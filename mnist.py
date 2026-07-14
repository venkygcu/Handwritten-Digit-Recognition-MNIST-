import numpy as np
from urllib import request
import gzip
import pickle
from pathlib import Path

filename = [
["training_images","train-images-idx3-ubyte.gz"],
["test_images","t10k-images-idx3-ubyte.gz"],
["training_labels","train-labels-idx1-ubyte.gz"],
["test_labels","t10k-labels-idx1-ubyte.gz"]
]

# The original Yann LeCun hosting endpoint is no longer available.  This
# mirror provides the same four canonical MNIST IDX gzip files.
BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
DATA_DIR = Path(__file__).resolve().parent

def download_mnist():
    for name in filename:
        destination = DATA_DIR / name[1]
        if destination.exists() and destination.stat().st_size > 0:
            print(f"Using existing {name[1]}...")
            continue

        print(f"Downloading {name[1]}...")
        try:
            request.urlretrieve(BASE_URL + name[1], destination)
        except Exception as error:
            destination.unlink(missing_ok=True)
            raise RuntimeError(
                f"Could not download {name[1]}. Check your internet connection "
                f"and try again."
            ) from error
    print("Download complete.")

def save_mnist():
    mnist = {}
    for name in filename[:2]:
        with gzip.open(DATA_DIR / name[1], 'rb') as f:
            mnist[name[0]] = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1,28*28)
    for name in filename[-2:]:
        with gzip.open(DATA_DIR / name[1], 'rb') as f:
            mnist[name[0]] = np.frombuffer(f.read(), np.uint8, offset=8)
    with open(DATA_DIR / "mnist.pkl", 'wb') as f:
        pickle.dump(mnist,f)
    print("Save complete.")

def init():
    download_mnist()
    save_mnist()

def load():
    with open(DATA_DIR / "mnist.pkl",'rb') as f:
        mnist = pickle.load(f)
    return mnist["training_images"], mnist["training_labels"], mnist["test_images"], mnist["test_labels"]

if __name__ == '__main__':
    init()
