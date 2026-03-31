"""Base class for LLM prompt parsers with retry and session history."""

import json
from abc import ABC
from pathlib import Path
from typing import Any, Dict

import markdown
from langchain.output_parsers import PydanticOutputParser
from langchain.schema import AIMessage, HumanMessage
from langchain_core.chat_history import (
    BaseChatMessageHistory,
    InMemoryChatMessageHistory,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI
from loguru import logger
from pydantic import BaseModel


class BaseParser(ABC):
    """Abstract base for LLM-backed prompt parsers with structured output.

    Manages prompt template loading, session history, structured output
    parsing with automatic retry, and streaming support.

    Args:
        llm: The ChatOpenAI language model instance.
        prompt_path: Path or filename for the system prompt template.
        pydantic_object: Optional Pydantic model class for output parsing.
        store: Optional shared session history store dictionary.
    """

    RETRY_PROMPT_TEMPLATE = (
        "An error occurred in the json parsing: '{err_detail}'."
        "Please re-output according to the format instructions. "
        "Don't give explanations or wrong answers."
    )

    def __init__(
        self,
        llm: ChatOpenAI,
        prompt_path,
        pydantic_object=None,
        store=None,
    ):
        prompt_path = Path(prompt_path)
        if prompt_path.exists():
            self.prompt_path = prompt_path
        else:
            if not prompt_path.suffix:
                prompt_path = prompt_path.with_suffix(".txt")
            self.prompt_path = (
                Path(__file__).parent.parent / "prompts" / prompt_path
            )
        assert self.prompt_path.exists(), (
            f"Prompt file [{self.prompt_path}] does not exist"
        )

        self.chat_template = None
        self.llm = llm
        self.store = store if store is not None else {}

        with open(self.prompt_path, "r", encoding="utf-8") as f:
            file_content = f.read()
            if prompt_path.suffix == ".md":
                system_msg = markdown.markdown(file_content)
            else:
                sections = file_content.split("###")
                system_msg = sections[-1]

        self.system_msg = system_msg
        self.parser = (
            PydanticOutputParser(pydantic_object=pydantic_object)
            if pydantic_object
            else None
        )
        self.template = self.load_template(self.parser)
        self.chain = self.template | self.llm
        self.with_message_history = RunnableWithMessageHistory(
            self.chain, self.get_session_history
        )

    def get_session_history(
        self, session_id: str
    ) -> BaseChatMessageHistory:
        """Retrieves or creates the chat history for a session.

        Args:
            session_id: Unique identifier for the conversation session.

        Returns:
            The session's chat message history.
        """
        if session_id not in self.store:
            self.store[session_id] = InMemoryChatMessageHistory()
        return self.store[session_id]

    def load_template(
        self, output_parser: PydanticOutputParser = None
    ) -> ChatPromptTemplate:
        """Builds the chat prompt template with format instructions.

        Args:
            output_parser: Optional parser whose format instructions are
                injected into the template.

        Returns:
            The configured ChatPromptTemplate.
        """
        placeholders = [
            ("system", self.system_msg),
            ("system", "{format_instructions}"),
            MessagesPlaceholder(variable_name="messages"),
        ]
        partial_vars = {
            "format_instructions": (
                output_parser.get_format_instructions()
                if output_parser is not None
                else None
            )
        }
        return ChatPromptTemplate(placeholders, partial_variables=partial_vars)

    def _add_retry_feedback(
        self, e: Exception, session_id: str
    ) -> HumanMessage:
        """Creates a retry prompt message from a parsing error.

        Args:
            e: The exception that caused the parsing failure.
            session_id: The current session identifier.

        Returns:
            A HumanMessage containing the retry instructions.
        """
        if hasattr(e, "errors"):
            err_detail = json.dumps(e.errors(), ensure_ascii=False, indent=2)
        else:
            err_detail = str(e)
        retry_prompt = self.RETRY_PROMPT_TEMPLATE.format(
            err_detail=err_detail
        )
        return HumanMessage(content=retry_prompt)

    def run(
        self,
        inputs: HumanMessage,
        session_id: str,
        max_retries: int = 5,
        *args,
        **kwargs,
    ) -> BaseModel:
        """Invokes the LLM chain and parses the structured response.

        Retries up to ``max_retries`` times on parsing failures, appending
        error feedback to guide the LLM toward valid output.

        Args:
            inputs: The user input message(s).
            session_id: Session identifier for history management.
            max_retries: Maximum number of retry attempts.

        Returns:
            The parsed Pydantic model instance, or raw content string if
            no parser is configured.

        Raises:
            RuntimeError: If parsing fails after all retries.
        """
        config = {
            "configurable": {"session_id": f"{session_id}"},
            "request_timeout": 30,
        }
        messages = inputs if isinstance(inputs, list) else [inputs]

        for attempt in range(1, max_retries + 1):
            resp: AIMessage = self.with_message_history.invoke(
                {"messages": messages}, config=config
            )
            resp.content = resp.content.replace("\u201c", '"').replace(
                "\u201d", '"'
            )
            if self.parser is None:
                return resp.content

            try:
                info = (
                    resp.content.replace("```json\n", "")
                    .replace("```", "")
                    .strip()
                    .replace("\n", "")
                )
                json.loads(info)
            except json.JSONDecodeError as e:
                if attempt < max_retries:
                    messages = self._add_retry_feedback(e, session_id)
                else:
                    raise RuntimeError(
                        f"Failed to parse after {max_retries} retries: {e}"
                    )
            else:
                try:
                    target = self.parser.parse(resp.content)
                    if attempt > 1:
                        self.delete_message(
                            session_id, -(2 * (attempt - 1)) - 1, -2
                        )
                    break
                except Exception as e:
                    if attempt < max_retries:
                        messages = self._add_retry_feedback(e, session_id)
                    else:
                        raise RuntimeError(
                            f"Failed to parse after {max_retries} retries: {e}"
                        )
        return target

    def run_stream(self, inputs: HumanMessage, max_retries: int = 3):
        """Streams LLM output with retry on parse failure.

        Yields text chunks as they arrive, then yields the parsed result.
        Retries the full stream if parsing fails.

        Args:
            inputs: The user input message.
            max_retries: Maximum number of retry attempts.

        Yields:
            Text chunks during streaming, then the parsed Pydantic object.

        Raises:
            ValueError: If the LLM is not configured for streaming.
            RuntimeError: If parsing fails after all retries.
        """
        prompt = self.template.format_prompt(input=inputs.content)
        messages = prompt.to_messages()
        if not getattr(self.llm, "streaming", False):
            raise ValueError(
                "LLM must be initialized with streaming=True for stream mode"
            )
        last_err = None

        for attempt in range(1, max_retries + 1):
            complete_content = ""
            for chunk in self.llm.stream(messages):
                delta = chunk.generations[0].message.content
                complete_content += delta
                yield delta

            messages.append(AIMessage(content=complete_content))
            try:
                parsed = self.parser.parse(complete_content)
                yield parsed
                return
            except Exception as e:
                last_err = e
                if attempt < max_retries:
                    self._add_retry_feedback(messages, e)
                else:
                    raise RuntimeError(
                        f"Failed to parse after {max_retries} stream retries"
                    ) from last_err

    def delete_message(
        self, session_id: str, start_index: int, end_index: int = None
    ) -> None:
        """Deletes messages from the session history by index range.

        Args:
            session_id: The session identifier.
            start_index: Start index (supports negative indexing).
            end_index: Optional end index (inclusive, supports negative).
                If None, only the message at start_index is deleted.

        Raises:
            IndexError: If the specified indices are out of range.
        """
        history = self.get_session_history(session_id)
        msgs = history.messages
        length = len(msgs)

        def norm(i: int) -> int:
            return i if i >= 0 else length + i

        if end_index is None:
            idx = norm(start_index)
            if not (0 <= idx < length):
                raise IndexError(f"Message index {start_index} out of range")
            del msgs[idx]
        else:
            s = norm(start_index)
            e = norm(end_index)
            if not (0 <= s < length and 0 <= e < length):
                raise IndexError(
                    f"Delete range [{start_index}, {end_index}] exceeds "
                    f"history length {length}"
                )
            if s <= e:
                del msgs[s : e + 1]
            else:
                del msgs[e : s + 1]

    def modify_message(
        self,
        session_id: str,
        index: int,
        new_content: str,
    ):
        """Replaces a message in session history and re-invokes the LLM.

        Args:
            session_id: The session identifier.
            index: Index of the message to modify.
            new_content: The replacement message content.

        Returns:
            The parsed Pydantic model from the LLM's new response.

        Raises:
            IndexError: If the index is out of range.
        """
        history = self.get_session_history(session_id)
        msgs = history.messages

        if not (0 <= index < len(msgs)):
            raise IndexError(f"Message index {index} out of range")
        orig = msgs[index]
        msgs[index] = (
            HumanMessage(content=new_content)
            if isinstance(orig, HumanMessage)
            else AIMessage(content=new_content)
        )

        config = {"configurable": {"session_id": session_id}}
        ai_msg = self.with_message_history.invoke(
            {"messages": msgs}, config=config
        )

        return self.parser.parse(ai_msg.content)
