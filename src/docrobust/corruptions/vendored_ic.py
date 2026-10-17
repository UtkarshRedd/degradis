# Copyright 2019 Evgenia Rusak and Oliver Bringmann
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ---------------------------------------------------------------------------
# Vendored into DocRobust from the "imagecorruptions" package
# (https://github.com/bethgelab/imagecorruptions), itself derived from the
# ImageNet-C corruption functions by Hendrycks & Dietterich
# (https://github.com/hendrycks/robustness). See NOTICE at the repo root.
#
# Modifications for DocRobust:
#   * kept ONLY: gaussian_noise, brightness, contrast, jpeg_compression,
#     pixelate, defocus_blur, motion_blur (+ their private helpers);
#   * removed the pkg_resources import and ALL weather corruptions
#     (frost/snow/fog/spatter) plus their now-unused helpers/assets;
#   * numpy>=2.0 / scikit-image>=0.26 patch policy: np.float_ -> np.float64,
#     multichannel=True -> channel_axis=-1 (no occurrences remain in the
#     retained functions after the deletions above);
#   * added DocRobust fast reimplementations (brightness_fast,
#     motion_blur_fast and their helpers, clearly marked below), parity-tested
#     against the originals in tests/test_corruptions_ic.py.
#
# Functions accept arbitrary HxW images (not just 224x224) and the original
# severity levels 1..5. gaussian_noise and motion_blur draw from GLOBAL
# np.random state (base.apply_corruption seeds it per call); the registered
# DocRobust corruptions instead use motion_blur_fast with an explicit rng.

import math
from io import BytesIO

import cv2
import numpy as np
import skimage as sk
from PIL import Image

# /////////////// Corruption Helpers ///////////////


def disk(radius, alias_blur=0.1, dtype=np.float32):
    if radius <= 8:
        L = np.arange(-8, 8 + 1)
        ksize = (3, 3)
    else:
        L = np.arange(-radius, radius + 1)
        ksize = (5, 5)
    X, Y = np.meshgrid(L, L)
    aliased_disk = np.array((X ** 2 + Y ** 2) <= radius ** 2, dtype=dtype)
    aliased_disk /= np.sum(aliased_disk)

    # supersample disk to antialias
    return cv2.GaussianBlur(aliased_disk, ksize=ksize, sigmaX=alias_blur)


def getOptimalKernelWidth1D(radius, sigma):
    return radius * 2 + 1


def gauss_function(x, mean, sigma):
    return (np.exp(- x**2 / (2 * (sigma**2)))) / (np.sqrt(2 * np.pi) * sigma)


def getMotionBlurKernel(width, sigma):
    k = gauss_function(np.arange(width), 0, sigma)
    Z = np.sum(k)
    return k/Z


def shift(image, dx, dy):
    if(dx < 0):
        shifted = np.roll(image, shift=image.shape[1]+dx, axis=1)
        shifted[:,dx:] = shifted[:,dx-1:dx]
    elif(dx > 0):
        shifted = np.roll(image, shift=dx, axis=1)
        shifted[:,:dx] = shifted[:,dx:dx+1]
    else:
        shifted = image

    if(dy < 0):
        shifted = np.roll(shifted, shift=image.shape[0]+dy, axis=0)
        shifted[dy:,:] = shifted[dy-1:dy,:]
    elif(dy > 0):
        shifted = np.roll(shifted, shift=dy, axis=0)
        shifted[:dy,:] = shifted[dy:dy+1,:]
    return shifted


def _motion_blur(x, radius, sigma, angle):
    width = getOptimalKernelWidth1D(radius, sigma)
    kernel = getMotionBlurKernel(width, sigma)
    point = (width * np.sin(np.deg2rad(angle)), width * np.cos(np.deg2rad(angle)))
    hypot = math.hypot(point[0], point[1])

    blurred = np.zeros_like(x, dtype=np.float32)
    for i in range(width):
        dy = -math.ceil(((i*point[0]) / hypot) - 0.5)
        dx = -math.ceil(((i*point[1]) / hypot) - 0.5)
        if (np.abs(dy) >= x.shape[0] or np.abs(dx) >= x.shape[1]):
            # simulated motion exceeded image borders
            break
        shifted = shift(x, dx, dy)
        blurred = blurred + kernel[i] * shifted
    return blurred

# /////////////// End Corruption Helpers ///////////////


# /////////////// Corruptions ///////////////

def gaussian_noise(x, severity=1):
    c = [.08, .12, 0.18, 0.26, 0.38][severity - 1]

    x = np.array(x) / 255.
    return np.clip(x + np.random.normal(size=x.shape, scale=c), 0, 1) * 255


def defocus_blur(x, severity=1):
    c = [(3, 0.1), (4, 0.5), (6, 0.5), (8, 0.5), (10, 0.5)][severity - 1]

    x = np.array(x) / 255.
    kernel = disk(radius=c[0], alias_blur=c[1])

    channels = []
    if len(x.shape) < 3 or x.shape[2] < 3:
        channels = np.array(cv2.filter2D(x, -1, kernel))
    else:
        for d in range(3):
            channels.append(cv2.filter2D(x[:, :, d], -1, kernel))
        channels = np.array(channels).transpose((1, 2, 0))

    return np.clip(channels, 0, 1) * 255


def motion_blur(x, severity=1):
    shape = np.array(x).shape
    c = [(10, 3), (15, 5), (15, 8), (15, 12), (20, 15)][severity - 1]
    x = np.array(x)

    angle = np.random.uniform(-45, 45)
    x = _motion_blur(x, radius=c[0], sigma=c[1], angle=angle)

    if len(x.shape) < 3 or x.shape[2] < 3:
        gray = np.clip(np.array(x).transpose((0, 1)), 0, 255)
        if len(shape) >= 3 or shape[2] >= 3:
            return np.stack([gray, gray, gray], axis=2)
        else:
            return gray
    else:
        return np.clip(x, 0, 255)


def contrast(x, severity=1):
    c = [0.4, .3, .2, .1, .05][severity - 1]

    x = np.array(x) / 255.
    means = np.mean(x, axis=(0, 1), keepdims=True)
    return np.clip((x - means) * c + means, 0, 1) * 255


def brightness(x, severity=1):
    c = [.1, .2, .3, .4, .5][severity - 1]

    x = np.array(x) / 255.

    if len(x.shape) < 3 or x.shape[2] < 3:
        x = np.clip(x + c, 0, 1)
    else:
        x = sk.color.rgb2hsv(x)
        x[:, :, 2] = np.clip(x[:, :, 2] + c, 0, 1)
        x = sk.color.hsv2rgb(x)

    return np.clip(x, 0, 1) * 255


def jpeg_compression(x, severity=1):
    c = [25, 18, 15, 10, 7][severity - 1]

    output = BytesIO()
    gray_scale = False
    if x.mode != 'RGB':
        gray_scale = True
        x = x.convert('RGB')
    x.save(output, 'JPEG', quality=c)
    x = Image.open(output)
    if gray_scale:
        x = x.convert('L')

    return x


def pixelate(x, severity=1):
    c = [0.6, 0.5, 0.4, 0.3, 0.25][severity - 1]

    x_shape = np.array(x).shape

    x = x.resize((int(x_shape[1] * c), int(x_shape[0] * c)), Image.BOX)

    x = x.resize((x_shape[1], x_shape[0]), Image.NEAREST)

    return x

# /////////////// End Corruptions ///////////////


# /////////////// DocRobust fast reimplementations ///////////////
# NOT part of the upstream package. Parity-tested against the originals above
# in tests/test_corruptions_ic.py; the registered corruptions use these.

def _hsv_value_shift(x, delta):
    """Closed form of the skimage HSV round-trip used by ``brightness``: with
    H and S fixed, every RGB component is proportional to V = max(R, G, B),
    so shifting V is a per-pixel rescale. Accepts signed ``delta`` (negative
    darkens, used by the dim_scan compound). Returns float64 in 0..255."""
    x = np.asarray(x, dtype=np.float64) / 255.
    v = x.max(axis=2)
    v_new = np.clip(v + delta, 0, 1)
    scale = np.divide(v_new, v, out=np.zeros_like(v), where=v > 0)
    out = x * scale[..., np.newaxis]
    out[v == 0] = max(delta, 0.)  # black pixels have S=0 -> grey at level delta
    return np.clip(out, 0, 1) * 255


def brightness_fast(x, severity=1):
    """Exact-parity fast ``brightness`` (no skimage HSV round-trip)."""
    c = [.1, .2, .3, .4, .5][severity - 1]
    return _hsv_value_shift(x, c)


def _motion_blur_kernel2d(radius, sigma, angle):
    """2D kernel with the SAME discrete taps/weights as ``_motion_blur``'s
    shift-and-accumulate loop, so cv2.filter2D(BORDER_REPLICATE) reproduces
    it: weight k[i] on a copy translated by (dx_i, dy_i) == a correlation tap
    at offset (-dy_i, -dx_i) from the anchor."""
    width = getOptimalKernelWidth1D(radius, sigma)
    k = getMotionBlurKernel(width, sigma)
    point = (width * np.sin(np.deg2rad(angle)), width * np.cos(np.deg2rad(angle)))
    hypot = math.hypot(point[0], point[1])

    kern = np.zeros((2 * width - 1, 2 * width - 1), dtype=np.float32)
    c0 = width - 1  # anchor (kernel center)
    for i in range(width):
        dy = -math.ceil(((i * point[0]) / hypot) - 0.5)
        dx = -math.ceil(((i * point[1]) / hypot) - 0.5)
        kern[c0 - dy, c0 - dx] += k[i]
    return kern


def motion_blur_fast(x, severity=1, angle=None, rng=None):
    """Fast ``motion_blur`` via a single oriented-line filter2D. ``angle``
    fixes the blur direction (parity tests); otherwise drawn from ``rng`` if
    given, else global np.random (original behavior). RGB input assumed.
    Returns float32 in 0..255."""
    c = [(10, 3), (15, 5), (15, 8), (15, 12), (20, 15)][severity - 1]
    if angle is None:
        angle = rng.uniform(-45, 45) if rng is not None else np.random.uniform(-45, 45)
    kern = _motion_blur_kernel2d(radius=c[0], sigma=c[1], angle=angle)
    out = cv2.filter2D(np.asarray(x, dtype=np.float32), -1, kern,
                       borderType=cv2.BORDER_REPLICATE)
    return np.clip(out, 0, 255)

# /////////////// End DocRobust fast reimplementations ///////////////
