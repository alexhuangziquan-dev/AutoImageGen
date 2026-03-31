"""Standalone object recognition pipeline using LLM-based instance segmentation."""

import json
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from loguru import logger
from tqdm import tqdm

from config import GLOBAL_CONFIG
from llm_object import ImageProcessor


class ObjectRecognition:
    """Detects and localizes objects in images using an LLM.

    Supports single-image and batch-directory processing with optional
    multithreaded execution and reference image comparison.

    Args:
        output_dir: Directory path for saving detection results.
        model_name: LLM backend identifier (currently only "chatgpt").
        is_debug: Enables debug mode (single-threaded, saves visualizations).
        max_num: Maximum number of images to process.
        ref_img_path: Optional path to a reference image for comparison.

    Raises:
        ValueError: If an unsupported model_name is provided.
    """

    def __init__(
        self,
        output_dir: str,
        model_name: str = "chatgpt",
        is_debug: bool = False,
        max_num: int = 2000,
        ref_img_path: str = None,
    ):
        if model_name == "chatgpt":
            self.llm = ChatOpenAI(**GLOBAL_CONFIG.get_config())
        else:
            raise ValueError(f"Unsupported model: {model_name}")

        self.example_dir: Path = Path(__file__).parents[0] / "examples"
        self.max_num = max_num
        self.model_name = model_name
        self.is_debug = is_debug
        self.ref_img_path = ref_img_path

        if self.is_debug:
            logger.debug("Debug mode enabled")

        self.image_processor = ImageProcessor()

        self.output_dir = Path(output_dir)
        if not self.output_dir.exists():
            self.output_dir.mkdir(parents=True)

    def evaluate(self, target_image_path: Path) -> str:
        """Runs object detection on a single image.

        Args:
            target_image_path: Path to the image to analyze.

        Returns:
            JSON string of detection results, or an error message string.
        """
        edited_img, _, _ = self.image_processor.load_image(target_image_path)
        edited_img_base64 = self.image_processor.get_base64(edited_img)
        image_info = self._get_image_info(edited_img_base64)
        try:
            response = self.ball_segments.run(image_info)
        except Exception as e:
            error_info = f"Error processing {target_image_path}: {e}"
            logger.error(traceback.format_exc())
            return error_info
        else:
            logger.info(response.model_dump_json())
            if self.is_debug:
                target_img = self.image_processor.draw_box(
                    edited_img, response, show_image=True
                )
                target_img_path = (
                    self.output_dir / f"{target_image_path.stem}_result.png"
                )
                target_img.save(target_img_path, format="PNG")
                logger.debug(f"Result image saved: {target_img_path}")
            return response.model_dump_json()

    def _get_image_info(self, edited_img_base64: str) -> HumanMessage:
        """Builds the LLM input message with optional reference image.

        Args:
            edited_img_base64: Base64-encoded target image.

        Returns:
            A HumanMessage containing the image(s) and detection prompt.
        """
        if self.ref_img_path:
            _, ref_img, _ = self.image_processor.load_image(self.ref_img_path)
            ref_img_base64 = self.image_processor.get_base64(ref_img)
            content = [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/webp;base64,{ref_img_base64}"
                    },
                },
                {
                    "type": "text",
                    "text": (
                        "The above image is a reference for the objects to "
                        "detect. Red box = basket, green box = ball."
                    ),
                },
            ]
        else:
            content = []
        content.extend(
            [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/webp;base64,{edited_img_base64}"
                    },
                },
                {
                    "type": "text",
                    "text": (
                        'Detect the 2d bounding boxes of the basket and the '
                        'ball (with "label" as topping description)'
                    ),
                },
            ]
        )
        return HumanMessage(content=content)

    def run(self, dataset_path: str) -> list:
        """Processes a single image or all images in a directory.

        In debug mode, runs single-threaded. Otherwise uses a thread pool
        with up to 8 workers.

        Args:
            dataset_path: Path to an image file or directory.

        Returns:
            A list of detection result JSON strings.

        Raises:
            ValueError: If the path is neither a file nor a directory.
        """
        dataset_path = Path(dataset_path)
        if dataset_path.is_file():
            image_path_list = [dataset_path]
        elif dataset_path.is_dir():
            image_path_list = ImageProcessor.get_dataset(dataset_path)
        else:
            raise ValueError(f"Invalid path: {dataset_path}")

        ret = []
        if self.is_debug:
            for image_path in image_path_list:
                ret.append(self.evaluate(image_path))
        else:
            with ThreadPoolExecutor(max_workers=8) as executor:
                future_to_path = {
                    executor.submit(self.evaluate, image_path): image_path
                    for image_path in image_path_list
                }
                for future in tqdm(
                    as_completed(future_to_path),
                    total=len(future_to_path),
                    desc="Processing images",
                ):
                    img_path = future_to_path[future]
                    try:
                        result = future.result()
                        ret.append(result)
                    except Exception as e:
                        logger.error(f"Error processing {img_path}: {e}")
                        logger.error(traceback.format_exc())

        with open(
            self.output_dir / "result.json", "w", encoding="utf-8"
        ) as f:
            json.dump(ret, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    object_rec = ObjectRecognition("./output", is_debug=True, ref_img_path=None)
    object_rec.run(
        r"E:\桌面\demo\resource\test_image\VID_20250408_193434_frame_000090.jpg"
    )
