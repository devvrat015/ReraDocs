"""Quick, standalone experiment (NOT wired into the production pipeline):

Question: can classical image processing (ruling-line detection + word
bounding boxes), with no LLM involved, recover the table structure that
flat OCR text lost on D4 (see report.md's manual validation — the
"Sold"/"Number of Flat" columns and the TOTAL row vanished from the plain
text stream)?

Method: detect horizontal/vertical ruling lines via OpenCV morphology,
turn them into row/column band boundaries, then bucket Tesseract's
word-level bounding boxes (from its iterator API, not just raw text)
into that grid. Standard "lattice"-style table reconstruction, same idea
as Camelot's line-based mode — no model, just geometry.

Ground truth (read directly off the rendered page image in the prior
session, reproduced here for comparison only):

  Sr | Wing/Bldg | Number of Flat | Carpet area | Sold | Reg. date
  1  | 1         | 255            | 17238.35    | 57   | from March-2021
  2  | 2         | 284            | 17759.74    | 0    |
  3  | 3         | 255            | 17252.08    | 0    |
  TOTAL |        | 794            | 52250.17    | 57   |
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("TESSDATA_PREFIX", r"C:\Users\LENOVO\AppData\Roaming\Python\share\tessdata")

import cv2
import numpy as np
import pymupdf
import tesserocr
from PIL import Image
from tesserocr import RIL, iterate_level

PDF_PATH = (
    r"D:\reraDocs\Development Dataset – Share with Devvrat-20261218T071539Z-1-001"
    r"\Development Dataset – Share with Devvrat\documents\P52100027644_ganga_asmi_sold_inventory.pdf"
)


def get_word_boxes(img: Image.Image) -> list[tuple[str, float, tuple[int, int, int, int]]]:
    api = tesserocr.PyTessBaseAPI(path=os.environ["TESSDATA_PREFIX"] + "\\", lang="eng")
    api.SetImage(img)
    api.Recognize()
    ri = api.GetIterator()
    words = []
    for r in iterate_level(ri, RIL.WORD):
        text = r.GetUTF8Text(RIL.WORD)
        if not text or not text.strip():
            continue
        conf = r.Confidence(RIL.WORD)
        bbox = r.BoundingBox(RIL.WORD)
        words.append((text.strip(), conf, bbox))
    return words


def detect_lines(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (horizontal_mask, vertical_mask) of detected ruling lines."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = binary.shape

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 40, 20), 1))
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel, iterations=1)

    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(h // 60, 20)))
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel, iterations=1)

    return horizontal, vertical


def band_centers(mask: np.ndarray, axis: int, min_run_frac: float = 0.25) -> list[int]:
    """Find coordinates of ruling lines: rows/cols where the mask has a
    long enough run of "on" pixels to be a real line, not OCR noise."""
    projection = mask.sum(axis=axis) / 255
    threshold = (mask.shape[axis] if axis == 1 else mask.shape[0]) * min_run_frac
    on = projection > threshold
    centers = []
    start = None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        elif not v and start is not None:
            centers.append((start + i - 1) // 2)
            start = None
    if start is not None:
        centers.append((start + len(on) - 1) // 2)
    return centers


def assign_to_grid(words, row_bounds: list[int], col_bounds: list[int]) -> list[list[str]]:
    n_rows = len(row_bounds) - 1
    n_cols = len(col_bounds) - 1
    grid: list[list[list[str]]] = [[[] for _ in range(n_cols)] for _ in range(n_rows)]
    unplaced = []
    for text, conf, (x0, y0, x1, y1) in words:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        row = next((i for i in range(n_rows) if row_bounds[i] <= cy < row_bounds[i + 1]), None)
        col = next((i for i in range(n_cols) if col_bounds[i] <= cx < col_bounds[i + 1]), None)
        if row is None or col is None:
            unplaced.append(text)
            continue
        grid[row][col].append(text)
    if unplaced:
        print(f"  ({len(unplaced)} words fell outside the detected grid: {unplaced[:15]})")
    return [[" ".join(cell) for cell in row] for row in grid]


def main_table_cluster(row_bounds: list[int]) -> list[int]:
    """Keep only the contiguous run of horizontal lines that actually
    bound the table — a page can have unrelated horizontal rules
    elsewhere (footer separators, etc.) picked up by the same detector.
    Splits on the single largest gap between consecutive lines."""
    if len(row_bounds) < 3:
        return row_bounds
    gaps = [row_bounds[i + 1] - row_bounds[i] for i in range(len(row_bounds) - 1)]
    biggest = max(range(len(gaps)), key=lambda i: gaps[i])
    # Keep whichever side of the biggest gap has more lines (the real table).
    before, after = row_bounds[: biggest + 1], row_bounds[biggest + 1 :]
    return before if len(before) >= len(after) else after


def main() -> None:
    doc = pymupdf.open(PDF_PATH)
    pix = doc[0].get_pixmap(dpi=300)
    img = Image.frombytes("RGB" if pix.n >= 3 else "L", (pix.width, pix.height), pix.samples)
    gray = np.array(img.convert("L"))

    words = get_word_boxes(img)
    print(f"{len(words)} words from Tesseract word-iterator")

    horizontal, vertical = detect_lines(gray)
    raw_row_bounds = band_centers(horizontal, axis=1)   # collapse columns -> row positions
    row_bounds = main_table_cluster(raw_row_bounds)
    if row_bounds != raw_row_bounds:
        print(f"Filtered {len(raw_row_bounds)} raw horizontal lines down to the table's own "
              f"{len(row_bounds)} (dropped lines outside the main cluster, e.g. footer rules)")

    # Threshold vertical lines relative to the table's own height, not the
    # whole page — a page-height threshold misses column dividers that
    # only span a few hundred pixels of a short table.
    table_top, table_bottom = row_bounds[0], row_bounds[-1]
    vertical_cropped = vertical[table_top:table_bottom, :]
    col_bounds = band_centers(vertical_cropped, axis=0, min_run_frac=0.5)
    print(f"Detected {len(row_bounds)} horizontal lines at y={row_bounds}")
    print(f"Detected {len(col_bounds)} vertical lines at x={col_bounds}")

    if len(row_bounds) < 2 or len(col_bounds) < 2:
        print("Not enough ruling lines detected to form a grid; aborting.")
        return

    # Restrict to the table's own bounding region (between first/last lines)
    # so title/signature text above/below the table isn't forced into it.
    import re
    punctuation_only = re.compile(r"^[^\w]+$")
    table_words = [
        w for w in words
        if row_bounds[0] <= (w[2][1] + w[2][3]) / 2 <= row_bounds[-1]
        and col_bounds[0] <= (w[2][0] + w[2][2]) / 2 <= col_bounds[-1]
        and not punctuation_only.match(w[0])  # drop stray ruling-line misreads ("|", etc.)
    ]
    print(f"{len(table_words)} of {len(words)} words fall inside the detected table region")

    grid = assign_to_grid(table_words, row_bounds, col_bounds)
    print("\nReconstructed grid:")
    for r in grid:
        print(" | ".join(c or "-" for c in r))


if __name__ == "__main__":
    main()
