"""Object moving modification model."""

from typing import List

from pydantic import Field

from .base import ModificationBase


class RepMovingModel(ModificationBase):
    """Represents an object moving operation.

    Attributes:
        name: The editing method identifier.
        description: Human-readable description of this method.
        result: Description of the object's final appearance after editing.
        end_point: Target center position for the moved object.
    """

    name: str = "Object_Moving"
    description: str = (
        "Procedure to move an object to a new location within the image."
    )
    result: str = Field(
        description=(
            "A detailed description of the final appearance of the object "
            "after editing"
        )
    )
    end_point: List[float] = Field(
        description=(
            "The end position of the center point of the moving object. "
            "Be careful not to go beyond the picture boundaries"
        )
    )

    def need_scales(self) -> list[str]:
        """Returns field names that require coordinate scaling."""
        return ["end_point"]
