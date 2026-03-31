"""Content dragging modification model."""

import random
from typing import List, Optional

import numpy as np
from pydantic import Field

from .base import ModificationBase


class RepContentDragModel(ModificationBase):
    """Represents a content dragging operation within an image.

    Drags content to a new location, replacing specific parts of an object
    and subsequently modifying the object's attributes.

    Attributes:
        name: The editing method identifier.
        description: Human-readable description of this method.
        end_point: The target position for the dragged content.
    """

    name: str = "Content_Dragging"
    description: str = (
        "Procedure for dragging content within an image to a new location, "
        "replacing specific parts of an object, and subsequently modifying "
        "the object's attributes."
    )
    end_point: Optional[List[float]] = Field(
        description="The end position of the dragging"
    )

    @classmethod
    def find_random_point_within_mask(
        cls, mask_image, center: tuple, radius: int = 20
    ) -> List[float]:
        """Finds a random point within a mask region near a center point.

        Args:
            mask_image: Binary mask image (non-zero pixels are valid).
            center: The (x, y) center coordinates to search around.
            radius: Maximum distance from center to search.

        Returns:
            A list [x, y] of the found point coordinates.

        Raises:
            ValueError: If no valid point is found within the radius after
                100 attempts.
        """
        x_center, y_center = center
        mask = np.array(mask_image) > 0
        height, width = mask.shape

        for _ in range(100):
            angle = random.uniform(0, 2 * np.pi)
            distance = random.uniform(0, radius)
            x = x_center + distance * np.cos(angle)
            y = y_center + distance * np.sin(angle)
            x_int, y_int = int(round(x)), int(round(y))
            try:
                if 0 <= x < width and 0 <= y < height and mask[y_int, x_int]:
                    cls.end_point = [x, y]
                    return [x, y]
            except Exception:
                continue

        raise ValueError("No valid point found within the specified radius.")
