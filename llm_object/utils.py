"""Utility functions for JSON I/O and bounding box visualization."""

import json
import random
from pathlib import Path
from typing import Any, Dict

from loguru import logger
from PIL import Image, ImageColor, ImageDraw, ImageFont

_ADDITIONAL_COLORS = [
    color_name for color_name, _ in ImageColor.colormap.items()
]


def load_json(
    file_path: Path, raise_exception: bool = True
) -> Dict[str, Any]:
    """Loads and parses a JSON file into a dictionary.

    Args:
        file_path: Path to the JSON file.
        raise_exception: If True, raises on errors; otherwise returns {}.

    Returns:
        The parsed JSON dictionary, or {} on non-fatal errors.

    Raises:
        FileNotFoundError: If the file does not exist (when raise_exception).
        ValueError: If the file is empty or not a dict (when raise_exception).
        json.JSONDecodeError: On JSON parse errors (when raise_exception).
    """
    def handle_error(message: str, exception: Exception = None):
        if raise_exception and exception:
            logger.error(message)
            raise exception
        return {}

    if not isinstance(file_path, Path):
        file_path = Path(file_path)

    if not file_path.is_file():
        return handle_error(
            f"{file_path} does not exist",
            FileNotFoundError(f"{file_path} does not exist"),
        )

    try:
        with file_path.open("r", encoding="utf-8") as json_file:
            content = json_file.read().strip()
            if not content:
                return handle_error(
                    f"{file_path} is empty",
                    ValueError(f"{file_path} is empty"),
                )

            data = json.loads(content, strict=False)
            if not isinstance(data, dict):
                return handle_error(
                    f"JSON in {file_path} is not a dict",
                    ValueError(f"JSON in {file_path} is not a dict"),
                )
            return data
    except (json.JSONDecodeError, IOError, OSError) as e:
        return handle_error(f"Error processing {file_path}: {e}", e)


def save_json(save_path: Path, result) -> None:
    """Saves data as a formatted JSON file.

    Args:
        save_path: Destination file path.
        result: The data to serialize (must be JSON-serializable).
    """
    if isinstance(save_path, str):
        save_path = Path(save_path)
    try:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=4, sort_keys=True, ensure_ascii=False)
        logger.info(f"JSON saved to {save_path}")
    except (IOError, OSError) as e:
        logger.error(f"Error writing to {save_path}: {e}")
    except TypeError as e:
        logger.error(f"JSON serialization failed: {e}")


def plot_bounding_boxes(im: Image.Image, bounding_boxes: str) -> None:
    """Draws labeled bounding boxes on an image from normalized coordinates.

    Expects bounding_boxes as a JSON string containing a list of objects,
    each with ``box_2d`` (normalized [y1, x1, y2, x2] out of 1000) and
    optional ``label`` fields.

    Args:
        im: The PIL Image to draw on (modified in place).
        bounding_boxes: JSON string of bounding box specifications.
    """
    img = im
    width, height = img.size
    print(img.size)
    draw = ImageDraw.Draw(img)

    colors = [
        "red", "green", "blue", "yellow", "orange", "pink", "purple",
        "brown", "gray", "beige", "turquoise", "cyan", "magenta", "lime",
        "navy", "maroon", "teal", "olive", "coral", "lavender", "violet",
        "gold", "silver",
    ] + _ADDITIONAL_COLORS

    font = ImageFont.truetype("NotoSansCJK-Regular.ttc", size=14)

    for i, bounding_box in enumerate(json.loads(bounding_boxes)):
        color = colors[i % len(colors)]

        abs_y1 = int(bounding_box["box_2d"][0] / 1000 * height)
        abs_x1 = int(bounding_box["box_2d"][1] / 1000 * width)
        abs_y2 = int(bounding_box["box_2d"][2] / 1000 * height)
        abs_x2 = int(bounding_box["box_2d"][3] / 1000 * width)

        if abs_x1 > abs_x2:
            abs_x1, abs_x2 = abs_x2, abs_x1
        if abs_y1 > abs_y2:
            abs_y1, abs_y2 = abs_y2, abs_y1

        draw.rectangle(
            ((abs_x1, abs_y1), (abs_x2, abs_y2)), outline=color, width=4
        )

        if "label" in bounding_box:
            draw.text(
                (abs_x1 + 8, abs_y1 + 6),
                bounding_box["label"],
                fill=color,
                font=font,
            )

    img.show()
