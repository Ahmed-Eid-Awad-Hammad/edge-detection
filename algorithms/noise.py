import cv2
import numpy as np
import algorithms.canny


def add_salt_and_pepper(image, amount=0.02):
    noisy = image.copy()

    h, w = noisy.shape[:2]
    count = int(amount * h * w)

    rng = np.random.default_rng()

    ys = rng.integers(0, h, count)
    xs = rng.integers(0, w, count)

    half = count // 2

    noisy[ys[:half], xs[:half]] = 0
    noisy[ys[half:], xs[half:]] = 255

    return noisy


def remove_noise(image, ksize=5):
    return cv2.medianBlur(image, ksize)

def edge_detect(image, amount=0.02, ksize=5, min_thre=100, max_thre=200):
    noisy = add_salt_and_pepper(image, amount)

    denoised = remove_noise(noisy, ksize)

    gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)

    edges = canny.edge_detect(blurred, min_thre, max_thre)

    return edges
