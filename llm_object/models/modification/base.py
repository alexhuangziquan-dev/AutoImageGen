"""Base model for image modification operations."""

from pydantic import BaseModel, Field


class ModificationBase(BaseModel):
    """Base fields shared by all modification types.

    Attributes:
        editing_procedure: Detailed description of the editing process,
            e.g. "Add a red flower with water droplets on the grass."
        edited_results: Comprehensive description of visual effects and
            changes after editing, including appearance, lighting, and
            environmental integration.
    """

    editing_procedure: str = Field(
        description=(
            "A detailed description of the object editing process, "
            "e.g. Add a red flower with water droplets on the grass."
        )
    )
    edited_results: str = Field(
        description=(
            "A comprehensive description of the visual effects and changes "
            "in the image after editing. Include details about the object's "
            "appearance, lighting, and integration with the environment."
        )
    )
