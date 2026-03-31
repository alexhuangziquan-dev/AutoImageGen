"""Object resizing modification model."""

from pydantic import Field

from .base import ModificationBase


class RepResizingModel(ModificationBase):
    """Represents an object resizing operation.

    Attributes:
        name: The editing method identifier.
        description: Human-readable description of this method.
        resizing_scale: The scaling factor to apply.
    """

    name: str = "Object_Resizing"
    description: str = "Procedure to resize an object within the image."
    resizing_scale: float = Field(description="Resizing Scaling")
