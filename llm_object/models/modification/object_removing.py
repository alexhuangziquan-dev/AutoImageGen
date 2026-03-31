"""Object removing modification model."""

from typing import List, Optional

from pydantic import Field

from .base import ModificationBase


class RepReMovingModel(ModificationBase):
    """Represents an object removal operation.

    Attributes:
        name: The editing method identifier.
        description: Human-readable description of this method.
        end_point: Optional target position for displaced content.
    """

    name: str = "Object_Removing"
    description: str = "Procedure to remove an object from the image."
    end_point: Optional[List[float]] = Field(
        description=(
            "The end position of the center point of the moving object. "
            "Be careful not to go beyond the picture boundaries"
        )
    )
