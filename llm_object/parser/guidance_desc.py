"""Guidance description parser for generating editing suggestions."""

import random
from typing import Any, Dict

from langchain.llms import BaseLLM
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import ChatPromptTemplate

from ..models.editing_method_enum import EditingMethodEnum
from ..models.object_model import ObjectModels
from .base_prompt import BaseParser


class GuidanceDescription(BaseParser):
    """Generates editing guidance descriptions for detected objects.

    Uses available editing methods to produce structured editing suggestions
    based on image analysis results.

    Args:
        llm: The language model instance.
    """

    def __init__(self, llm: BaseLLM):
        prompt_path = "guidance_desc.txt"
        super().__init__(llm, prompt_path, ObjectModels)

    def system_template(
        self, output_parser: PydanticOutputParser = None
    ) -> ChatPromptTemplate:
        """Builds the system prompt template with editing method context.

        Args:
            output_parser: Optional parser for format instructions.

        Returns:
            The configured ChatPromptTemplate.
        """
        placeholders = [
            ("system", self.system_msg),
            (
                "system",
                "All available editing methods:{available_editing_methods}",
            ),
            ("system", "{format_instructions}"),
            ("placeholder", "{image_data}"),
        ]
        partial_vars = {
            "format_instructions": (
                output_parser.get_format_instructions()
                if output_parser is not None
                else None
            )
        }
        return ChatPromptTemplate(placeholders, partial_variables=partial_vars)

    def run(self, image_data: Dict[str, Any]) -> ObjectModels | Dict[str, Any]:
        """Generates editing guidance for the given image data.

        Args:
            image_data: Dictionary containing image information for the LLM.

        Returns:
            Parsed ObjectModels on success, or an error dictionary on failure.
        """
        available_editing_methods = []
        for value in EditingMethodEnum.values():
            available_editing_methods.append(value.get_editing_method_info())
        random.shuffle(available_editing_methods)

        input_variables = {
            "image_data": [image_data],
            "available_editing_methods": str(available_editing_methods),
        }
        try:
            return self.chain.invoke(input_variables)
        except Exception as e:
            return {"error": e}
