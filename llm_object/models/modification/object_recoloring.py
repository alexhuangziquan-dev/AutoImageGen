"""Object recoloring modification model."""

from .base import ModificationBase


class RepRecoloringModel(ModificationBase):
    """Represents an object recoloring operation.

    Attributes:
        name: The editing method identifier.
        description: Human-readable description of this method.
    """

    name: str = "Object_Recoloring"
    description: str = (
        "Procedure to change the color of an object within the image."
    )
