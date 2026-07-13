import numpy as np
from PIL import Image
import cv2


def load_image(path: str, size=(512, 512)) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img = img.resize(size, Image.LANCZOS)
    return img


def save_image(img: Image.Image, path: str):
    img.save(path, quality=95)


def make_binary_mask(mask: Image.Image, threshold=127) -> Image.Image:
    arr = np.array(mask.convert("L"))
    binary = (arr > threshold).astype(np.uint8) * 255
    return Image.fromarray(binary)


def random_mask(size, density=0.3, seed=None):
    rng = np.random.RandomState(seed)
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    num = max(1, int(density * 8))
    for _ in range(num):
        cx = rng.randint(0, size[0])
        cy = rng.randint(0, size[1])
        rx = rng.randint(size[0] // 10, size[0] // 3)
        ry = rng.randint(size[1] // 10, size[1] // 3)
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
    return Image.fromarray(mask)


def composite_with_mask(original: Image.Image, generated: Image.Image, mask: Image.Image) -> Image.Image:
    mask_bin = make_binary_mask(mask)
    return Image.composite(generated, original, mask_bin)
