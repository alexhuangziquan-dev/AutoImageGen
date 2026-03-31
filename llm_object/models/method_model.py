"""Pydantic models for editing method responses."""

from pydantic import BaseModel, Field


class MethodModels(BaseModel):
    """A single editing method specification.

    Attributes:
        edit_method: The selected editing method name.
        edit_target: The target object being edited.
        edit_process: Specific prompt describing the edit content.
    """

    edit_method: str = Field(..., description="The selected editing method")
    edit_target: str = Field(..., description="The target object being edited")
    edit_process: str = Field(
        ...,
        description="Specific prompt words regarding the edited content",
    )


class ResponseMethod(BaseModel):
    """Collection of editing methods from creative suggestion generation.

    Attributes:
        objects: List of editing method specifications.
    """

    objects: list[MethodModels] = Field(
        ..., description="List of Editing method"
    )

    @classmethod
    def from_list(cls, items: list[dict]) -> "ResponseMethod":
        """Constructs a ResponseMethod from a list of dictionaries.

        Args:
            items: List of dicts, each containing fields for MethodModels.

        Returns:
            A new ResponseMethod instance.
        """
        return cls(objects=[MethodModels(**item) for item in items])
