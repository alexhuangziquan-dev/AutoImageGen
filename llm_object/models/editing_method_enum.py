"""Dynamic registry of available image editing methods."""

import json
from dataclasses import dataclass
from typing import Dict, List, Type

from pydantic import BaseModel

from .modification import (
    RepContentDragModel,
    RepGenerationModel,
    RepMovingModel,
    RepRecoloringModel,
    RepReMovingModel,
    RepResizingModel,
)


@dataclass(frozen=True)
class EditingMethod:
    """Immutable descriptor for an image editing method.

    Attributes:
        name: Unique method identifier.
        description: Human-readable description of the method.
        format: JSON schema string derived from the model fields.
        model: The Pydantic model class for this method.
    """

    name: str
    description: str
    format: str
    model: Type[BaseModel]

    def get_editing_method_info(self) -> str:
        """Returns a formatted summary of this editing method."""
        return f"Method Name: {self.name} \n Method Description: {self.description}"


def generate_format(model: Type[BaseModel]) -> str:
    """Generates a JSON format string from a Pydantic model's fields.

    Args:
        model: The Pydantic model class.

    Returns:
        A JSON-formatted string representing the method's parameters.
    """
    format_dict = {}
    for field_name, field in model.model_fields.items():
        if field_name in {"name", "description"}:
            continue
        format_dict[field_name] = f"<{field}>"
    return json.dumps(format_dict, ensure_ascii=False, indent=4)


def create_editing_method_enum(
    models: List[Type[BaseModel]],
) -> Dict[str, EditingMethod]:
    """Creates a registry of editing methods from Pydantic model classes.

    Args:
        models: A list of Pydantic model classes, each with ``name`` and
            ``description`` default field values.

    Returns:
        A dictionary mapping method names to EditingMethod instances.
    """
    enum_members: Dict[str, EditingMethod] = {}
    for model in models:
        name = model.model_fields["name"].default
        description = model.model_fields["description"].default
        enum_members[name] = EditingMethod(
            name=name,
            description=description,
            format=generate_format(model),
            model=model,
        )
    return enum_members


_MODELS_LIST = [
    RepMovingModel,
    RepRecoloringModel,
    RepResizingModel,
    RepReMovingModel,
    RepGenerationModel,
    RepContentDragModel,
]

EditingMethodEnum = create_editing_method_enum(_MODELS_LIST)
