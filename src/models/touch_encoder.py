"""The touch encoder: the touch vector (B, in_dim) -> (B, num_tokens, width) soft tokens. Needs jax and flax only (not openpi), so that it is tested on its own
(tests/test_touch_encoder.py); src/models/touch_models.py puts it in the models and re-exports it.

    linear   one linear map                                               vector -> tokens
    mlp      linear -> swish -> linear (like openpi's own time MLP)       the default; what every run of the first study used
    cnn      the taxels go through a small convolutional network (below), the force part is concatenated to its features, then linear -> swish -> linear

The CNN follows the layout of the touch vector (src/touch/features.py): [force part | taxels (56, C order)], the taxels being the LAST 56 entries when they are
switched on. The 56 values are the 2 fingers x 7 x 4 zones of the pads; they are read as a 7 x 4 image with one channel per finger (NHWC, (7, 4, 2)), so that a
convolution sees a zone and its neighbours on the same pad, and the two fingers at the same place. With the EXTRACTED features (src/touch/extract.py) the image has 4 channels (the taxel
force and the taxel contrast of each finger, 112 entries at the end of the vector, `grid_channels=4`); everything else is the same. Then:

    taxels (7, 4, 2) -> [conv k x k, "same" padding -> swish] x len(channels) -> flatten (7 * 4 * channels[-1])
    concatenated with the force part (wrist force, grip effort; nothing for a vector of taxels alone) -> linear (hidden) -> swish -> linear (num_tokens * width)

No pooling (the grid has 28 zones) and no normalisation layer. The input is the vector as the model is given it (sign(x) * log1p(|x|) on each entry, src/touch/features.py).
Needs the taxels: a vector without them (E3, the force alone) has no image to convolve, `encoder: cnn` then raises (the injection says so before anything is built).

As for the other encoders, the output layer starts at zero (weights and bias): at initialisation the tokens are zero vectors. The parameters are
`touch_encoder/{conv_0, conv_1, ..., hidden, out}/{kernel, bias}` (`hidden` and `out` as for the "mlp"; `linear` has `out` only).
"""
from __future__ import annotations

from typing import Sequence, Tuple

import flax.nnx as nnx
import jax.numpy as jnp

TACTILE_SHAPE = (2, 7, 4)                                                    # fingers, rows, columns: src/touch/features.py TACTILE_SHAPE
TACTILE_DIM = TACTILE_SHAPE[0] * TACTILE_SHAPE[1] * TACTILE_SHAPE[2]         # 56
IMAGE_SHAPE = (TACTILE_SHAPE[1], TACTILE_SHAPE[2], TACTILE_SHAPE[0])         # (7, 4, 2): height, width, channels (one per finger)
CELLS = TACTILE_SHAPE[1] * TACTILE_SHAPE[2]                                  # 28 zones per finger
DEFAULT_GRID_CHANNELS = TACTILE_SHAPE[0]                                     # 2: the raw taxels; 4 with the extracted features (force and contrast of each finger)
ENCODERS = ("linear", "mlp", "cnn")
DEFAULT_CNN_CHANNELS: Tuple[int, ...] = (16, 32)
DEFAULT_CNN_KERNEL = 3


def taxel_image(touch, force_dim: int, channels: int = DEFAULT_GRID_CHANNELS):
    """The taxel images of a batch of touch vectors (..., in_dim) as (N, 7, 4, channels): the last `channels` * 28 entries of each vector, (channels, 7, 4) -> (7, 4, channels); N is the product
    of the leading dimensions. channels = 2 for the raw taxels (one per finger), 4 for the extracted features."""
    taxels = touch[..., force_dim:]
    if taxels.shape[-1] != channels * CELLS:
        raise ValueError(f"the touch vector has {touch.shape[-1]} entries and the force part is {force_dim}: {taxels.shape[-1]} are left for the taxel image(s), expected {channels * CELLS}")
    grid = taxels.reshape(-1, channels, TACTILE_SHAPE[1], TACTILE_SHAPE[2])  # (N, channel, row, column)
    return jnp.transpose(grid, (0, 2, 3, 1))                                 # (N, row, column, channel)


class TouchEncoder(nnx.Module):
    """touch vector (B, in_dim) -> (B, num_tokens, width). `encoder`: "linear", "mlp" or "cnn" (module docstring). The output layer is initialised to zero (weights and bias).

    `force_dim` (cnn only): how many entries of the vector come before the taxels (4 with the measured force, 7 with the proxy, 0 for the taxels alone); the taxels are the 56 last
    (`grid_channels` * 28 last: 112 with the extracted features, whose "force part" is then their 21 non-image features).
    `cnn_channels`, `cnn_kernel` (cnn only): the output channels of each convolution, and their (square) kernel size."""

    def __init__(self, in_dim: int, width: int, *, encoder: str, hidden: int, num_tokens: int, rngs: nnx.Rngs,
                 force_dim: int = 0, cnn_channels: Sequence[int] = DEFAULT_CNN_CHANNELS, cnn_kernel: int = DEFAULT_CNN_KERNEL,
                 grid_channels: int = DEFAULT_GRID_CHANNELS):
        if encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}, got {encoder!r}")
        zeros = nnx.initializers.zeros_init()
        self.num_tokens, self.width = num_tokens, width
        self.encoder = encoder
        self.force_dim = force_dim
        self.grid_channels = int(grid_channels)
        self.n_conv = 0
        features = in_dim
        if encoder == "cnn":
            grid = self.grid_channels * CELLS
            if self.grid_channels < 1 or force_dim < 0 or force_dim + grid != in_dim:
                raise ValueError(f"encoder cnn reads the taxels as the last {grid} entries of the vector: in_dim {in_dim} and force_dim {force_dim} do not leave exactly {grid} "
                                 f"(it needs the taxels: use_tactile: true)")
            channels = tuple(int(c) for c in cnn_channels)
            if not channels or any(c < 1 for c in channels) or cnn_kernel < 1:
                raise ValueError(f"cnn_channels must be a non-empty list of positive integers and cnn_kernel a positive integer, got {cnn_channels!r}, {cnn_kernel!r}")
            previous = self.grid_channels
            for i, c in enumerate(channels):
                setattr(self, f"conv_{i}", nnx.Conv(previous, c, kernel_size=(cnn_kernel, cnn_kernel), padding="SAME", rngs=rngs))
                previous = c
            self.n_conv = len(channels)
            features = IMAGE_SHAPE[0] * IMAGE_SHAPE[1] * channels[-1] + force_dim
        self.hidden = nnx.Linear(features, hidden, rngs=rngs) if encoder in ("mlp", "cnn") else None
        self.out = nnx.Linear(hidden if self.hidden is not None else in_dim, num_tokens * width, kernel_init=zeros, bias_init=zeros, rngs=rngs)

    def _features(self, x):
        """cnn: the flattened convolution features of the taxels, then the force part."""
        lead = x.shape[:-1]
        y = taxel_image(x, self.force_dim, self.grid_channels)
        for i in range(self.n_conv):
            y = nnx.swish(getattr(self, f"conv_{i}")(y))
        y = y.reshape(*lead, -1)
        return jnp.concatenate([y, x[..., :self.force_dim]], axis=-1) if self.force_dim else y

    def __call__(self, touch):
        x = touch.astype(jnp.float32)
        if self.encoder == "cnn":
            x = self._features(x)
        if self.hidden is not None:
            x = nnx.swish(self.hidden(x))
        y = self.out(x)
        return y.reshape(*y.shape[:-1], self.num_tokens, self.width)
