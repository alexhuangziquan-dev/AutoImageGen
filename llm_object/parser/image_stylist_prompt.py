"""Image stylist prompt parser for creative editing suggestions."""

from typing import Any, Dict, List, Type

from langchain.llms import BaseLLM
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import ChatPromptTemplate
from pydantic import BaseModel, create_model

from ..models import ResponseMethod
from ..models.editing_method_enum import EditingMethodEnum
from .base_prompt import BaseParser


class ImageStylistPrompt(BaseParser):
    """Generates creative editing suggestions based on available methods.

    Dynamically combines all editing method models and provides them as
    context to the LLM for generating diverse editing ideas.

    Args:
        llm: The language model instance.
        store: Optional shared session history store.
    """

    def __init__(self, llm: BaseLLM, store: Dict[str, Any] = None):
        prompt_path = "edited_desc.txt"
        self.combine, self.edited_method_info = (
            self._get_all_editing_methods()
        )
        super().__init__(llm, prompt_path, ResponseMethod, store=store)

    @staticmethod
    def create_combined_model(
        model_name: str, models: List[Type[BaseModel]]
    ) -> Type[BaseModel]:
        """Dynamically creates a Pydantic model combining multiple models.

        Each input model becomes a required field in the combined model,
        keyed by its class name.

        Args:
            model_name: Name for the new combined model class.
            models: List of Pydantic model classes to combine.

        Returns:
            A new Pydantic model class with each input model as a field.

        Raises:
            ValueError: If the models list is empty or contains name conflicts.
        """
        if not models:
            raise ValueError("Models list must not be empty")

        fields = {}
        for model in models:
            field_name = model.__name__
            if field_name in fields:
                raise ValueError(
                    f"Field name conflict: {field_name} already exists"
                )
            fields[field_name] = (model, ...)

        return create_model(model_name, **fields)

    def load_template(
        self, output_parser: PydanticOutputParser = None
    ) -> ChatPromptTemplate:
        """Builds the prompt template with editing method descriptions.

        Args:
            output_parser: Optional parser for format instructions.

        Returns:
            The configured ChatPromptTemplate.
        """
        placeholders = [
            ("system", self.system_msg),
            (
                "system",
                f"Optional editing methods:{self.edited_method_info}",
            ),
            ("system", "{format_instructions}"),
            ("placeholder", "{image_data}"),
            ("user", "{image_info}"),
        ]
        partial_vars = {
            "format_instructions": (
                output_parser.get_format_instructions()
                if output_parser is not None
                else None
            )
        }
        return ChatPromptTemplate(placeholders, partial_variables=partial_vars)

    def _get_all_editing_methods(self) -> tuple[Type[BaseModel], str]:
        """Collects all registered editing methods and their descriptions.

        Returns:
            A tuple of (combined_model_class, method_descriptions_string).
        """
        edited_method_info = ""
        combine = []
        for name, detail in EditingMethodEnum.items():
            edited_method_info += f"{detail.get_editing_method_info()} \n"
            combine.append(detail.model)
        combine_model = self.create_combined_model("CombinedModel", combine)
        return combine_model, edited_method_info
