"""Encode one stride (12 numbers) as a QR code image.

Only gait features go into the code. The severity and the subject name never do, because a
model could otherwise read the answer from the image.
"""

from __future__ import annotations

import numpy as np
import qrcode
from qrcode.constants import ERROR_CORRECT_M

VERSION = 6  # 41 x 41 modules, up to 106 bytes at error correction level M
BORDER = 4
SIDE = 17 + 4 * VERSION + 2 * BORDER


def payload(row: np.ndarray) -> str:
    """Fixed-width text, so a given digit always lands on the same modules."""
    return ",".join(f"{value:07.3f}" for value in row)


def encode(row: np.ndarray) -> np.ndarray:
    code = qrcode.QRCode(
        version=VERSION, error_correction=ERROR_CORRECT_M, border=BORDER, mask_pattern=0
    )
    code.add_data(payload(row), optimize=0)
    code.make(fit=False)
    return np.where(np.array(code.get_matrix()), 0, 255).astype(np.uint8)


def encode_all(features: np.ndarray) -> np.ndarray:
    """Return an array of shape (rows, SIDE, SIDE), one pixel per QR module."""
    return np.stack([encode(row) for row in features])
