"""End-to-end pipeline: image analysis, creative styling, and editing."""

from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from loguru import logger

import llm_object.utils as utils

from .parser import ImageAnalystPrompt, ImageEditorPrompt, ImageStylistPrompt
from .processor.image_processor import ImageProcessor


class Pipeline:
    """Orchestrates the full image editing workflow.

    Runs image analysis, creative styling suggestions, and editing in
    sequence for a given image.

    Args:
        config: LLM client configuration dictionary.
        img_dir: Directory containing input images.
        out_dir: Directory for saving output results.
    """

    def __init__(self, config: dict, img_dir: Path, out_dir: str = "output"):
        self.image_processor = ImageProcessor()
        self.llm = ChatOpenAI(**config)
        self.store = {}

        self.image_analyst = ImageAnalystPrompt(self.llm, self.store)
        self.image_stylist = ImageStylistPrompt(self.llm, self.store)
        self.image_editor = ImageEditorPrompt(self.llm, self.store)

        self.img_dir: Path = Path(img_dir)
        self.output_dir: Path = Path(out_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_image_data(self, image_path: Path) -> HumanMessage:
        """Loads an image and wraps it as an LLM-ready message.

        Args:
            image_path: Path to the image file.

        Returns:
            A HumanMessage containing the base64-encoded image.
        """
        src_img, trans_img, scale_factor = self.image_processor.load_image(
            image_path
        )
        image_info = HumanMessage(
            content=[
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/webp;base64,"
                        f"{self.image_processor.get_base64(src_img)}"
                    },
                }
            ]
        )
        return image_info

    def run(self, image_path: Path) -> dict:
        """Runs the full pipeline on a single image.

        Args:
            image_path: Relative path to the image within img_dir.

        Returns:
            A dictionary containing analysis and editing results.

        Raises:
            FileNotFoundError: If the image file does not exist.
        """
        image_path = self.img_dir / image_path
        if not image_path.exists():
            logger.error("Image file not found: {image_path}")
            raise FileNotFoundError(f"Image file not found: {image_path}")

        logger.info(f"Processing image: {image_path}")

        image_data = self.load_image_data(image_path)
        image_analyst = self.image_analyst.run(image_data, image_path.name)
        image_stylist = self.image_stylist.run([], session_id=image_path.name)
        history = self.image_stylist.get_session_history(image_path.name)
        image_stylist = history.messages[-1].content
