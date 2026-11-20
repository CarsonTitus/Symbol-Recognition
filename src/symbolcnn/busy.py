"""
busy.py - paste a clean drawing onto a real photo, so the model learns to ignore clutter.

What this does:
    BusyBackground(background_files)(drawing) returns a new 224x224 picture:
      1. a random square cut from a random real photo (desk, room, street...),
      2. usually a light "card" (a rotated paper-colored rectangle) on top, often with its
         edges in view, like a notecard lying on a table,
      3. the drawing's pen strokes ("ink") laid onto the card or photo, a bit smaller
         than the frame and not always centered,
      4. sometimes a few short stray marks on the card.
    The label does not change: the drawing is still the main thing in the picture.

How the ink is found:
    The public drawings are dark (or colored) strokes on a light, nearly plain background.
    Each pixel's distance from that background color says how much "ink" it is (0 = paper,
    1 = full ink). Only the ink is copied, so the drawing's own white paper disappears and
    the new background shows through.

Why:
    In phone tests the model failed when anything else was in the aiming box (a hand,
    a desk, the card's own edges), because every training image was one clean shape on
    plain white. This teaches "find the shape among other things" (CLAUDE.md §7).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Which training images get busy backgrounds: the drawings. Photos already have real backgrounds.
DRAWN_SOURCES = ("hds", "quickdraw", "kaggle.")


def is_drawn(source: str, prefixes=DRAWN_SOURCES) -> bool:
    return any(source == p or (p.endswith(".") and source.startswith(p)) for p in prefixes)


def ink_alpha(drawing: np.ndarray) -> np.ndarray:
    """How much each pixel is ink (0-1), judged by its distance from the paper color."""
    border = np.concatenate([drawing[0], drawing[-1], drawing[:, 0], drawing[:, -1]]).astype(np.float32)
    paper = np.median(border, axis=0)
    distance = np.linalg.norm(drawing.astype(np.float32) - paper, axis=2)
    return np.clip((distance - 25) / 90, 0, 1)        # below 25 = paper noise; 115+ = full ink


class BusyBackground:
    """Callable: drawing (H, W, 3 uint8, light background) -> same-size picture with a busy background."""

    def __init__(self, background_files: list[Path], card_p: float = 0.7, scale=(0.45, 0.95),
                 stray_marks_p: float = 0.2):
        self.backgrounds = [Path(f) for f in background_files]
        self.card_p = card_p
        self.scale = scale
        self.stray_marks_p = stray_marks_p

    def random_background(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """A random square cut from a random photo, resized to size x size."""
        photo = cv2.cvtColor(cv2.imread(str(self.backgrounds[rng.integers(len(self.backgrounds))])), cv2.COLOR_BGR2RGB)
        height, width = photo.shape[:2]
        side = int(min(height, width) * rng.uniform(0.35, 1.0))
        top, left = rng.integers(0, height - side + 1), rng.integers(0, width - side + 1)
        return cv2.resize(photo[top:top + side, left:left + side], (size, size), interpolation=cv2.INTER_AREA)

    def add_card(self, canvas: np.ndarray, rng: np.random.Generator) -> None:
        """Draw a light, slightly tinted, rotated rectangle (a notecard) onto the canvas."""
        size = canvas.shape[0]
        card_w, card_h = size * rng.uniform(0.75, 1.5), size * rng.uniform(0.6, 1.3)
        center = (size / 2 + rng.uniform(-0.15, 0.15) * size, size / 2 + rng.uniform(-0.15, 0.15) * size)
        corners = cv2.boxPoints((center, (card_w, card_h), rng.uniform(-30, 30))).astype(np.int32)
        shade = rng.uniform(200, 255)
        color = tuple(float(np.clip(shade + rng.uniform(-15, 15), 0, 255)) for _ in range(3))
        cv2.fillPoly(canvas, [corners], color)

    def add_stray_marks(self, canvas: np.ndarray, rng: np.random.Generator) -> None:
        """A few short, thin, light-gray lines near the edges (smudges, other pen marks)."""
        size = canvas.shape[0]
        for _ in range(rng.integers(1, 4)):
            x, y = (rng.uniform(0, 0.25) if rng.random() < 0.5 else rng.uniform(0.75, 1.0)) * size, rng.uniform(0, 1) * size
            angle, length = rng.uniform(0, np.pi), rng.uniform(0.05, 0.15) * size
            end = (int(x + length * np.cos(angle)), int(y + length * np.sin(angle)))
            gray = float(rng.uniform(90, 170))
            cv2.line(canvas, (int(x), int(y)), end, (gray, gray, gray), int(rng.integers(1, 3)), cv2.LINE_AA)

    def __call__(self, drawing: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        size = drawing.shape[0]
        canvas = self.random_background(size, rng).astype(np.float32)
        if rng.random() < self.card_p:
            self.add_card(canvas, rng)
        if rng.random() < self.stray_marks_p:
            self.add_stray_marks(canvas, rng)

        # Shrink the drawing and place it near the middle.
        side = int(size * rng.uniform(*self.scale))
        small = cv2.resize(drawing, (side, side), interpolation=cv2.INTER_AREA)
        alpha = ink_alpha(small)[..., None]
        room = size - side
        left = int(np.clip(room / 2 + rng.uniform(-0.3, 0.3) * room, 0, room))
        top = int(np.clip(room / 2 + rng.uniform(-0.3, 0.3) * room, 0, room))
        region = canvas[top:top + side, left:left + side]
        canvas[top:top + side, left:left + side] = region * (1 - alpha) + small.astype(np.float32) * alpha
        return np.clip(canvas, 0, 255).astype(np.uint8)
