"""Pydantic models for object detection responses."""

from pydantic import BaseModel, Field


class ObjectModels(BaseModel):
    """A single detected object with label and caption.

    Attributes:
        label: The label of the object.
        caption: The caption using referential expressions.
    """

    label: str = Field(..., description="The label of the object.")
    caption: str = Field(
        ...,
        description="The caption of the object, using referential expressions.",
    )


class ResponseObject(BaseModel):
    """Collection of detected objects from image analysis.

    Attributes:
        objects: List of detected objects with labels and bounding boxes.
    """

    objects: list[ObjectModels] = Field(
        ...,
        description=(
            "List of detected objects with their labels and bounding boxes."
        ),
    )

    @classmethod
    def from_list(cls, items: list[dict]) -> "ResponseObject":
        """Constructs a ResponseObject from a list of dictionaries.

        Args:
            items: List of dicts, each containing fields for ObjectModels.

        Returns:
            A new ResponseObject instance.
        """
        return cls(objects=[ObjectModels(**item) for item in items])
