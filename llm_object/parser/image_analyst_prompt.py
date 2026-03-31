"""Image analyst prompt parser for object detection and description."""

from typing import Any, Dict

from langchain.llms import BaseLLM
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import ChatPromptTemplate

from ..models.object_model import ResponseObject
from .base_prompt import BaseParser


class ImageAnalystPrompt(BaseParser):
    """Parses LLM responses for image analysis into structured objects.

    Args:
        llm: The language model instance.
        store: Optional shared session history store.
    """

    def __init__(self, llm: BaseLLM, store: Dict[str, Any] = None):
        class_name = self.__class__.__name__
        super().__init__(llm, class_name, ResponseObject, store=store)

    def system_template(
        self, output_parser: PydanticOutputParser = None
    ) -> ChatPromptTemplate:
        """Builds the system prompt template for image analysis.

        Args:
            output_parser: Optional parser for format instructions.

        Returns:
            The configured ChatPromptTemplate.
        """
        placeholders = [
            ("system", self.system_msg),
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
