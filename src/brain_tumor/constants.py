"""Project-wide constants shared by the data, model and app code."""

from __future__ import annotations

#: Side length (pixels) of the square images used by every model.
IMG_SIZE = 224

#: Class names in the order used for the integer labels 0, 1, 2.
#: The Figshare ``.mat`` files store labels 1, 2, 3 (see ``MAT_LABELS``); the
#: pipeline subtracts one so that the integer labels index into this list.
CLASS_NAMES = ["meningioma", "glioma", "pituitary"]
NUM_CLASSES = len(CLASS_NAMES)

#: Label codes used inside the original Figshare ``.mat`` files.
MAT_LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}

#: ImageNet statistics expected by the torchvision pretrained backbones.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

#: Seed used by every notebook and the default for the command-line tools.
DEFAULT_SEED = 42

#: Name of the cached, preprocessed dataset written by ``prepare_data``.
CACHE_FILENAME_TEMPLATE = "preprocessed_{size}.npz"

#: Dataset splits, in the order they are stored.
SPLITS = ("train", "val", "test")

#: Figshare article that hosts the public dataset.
FIGSHARE_ARTICLE_ID = 1512427
FIGSHARE_API_URL = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}"
