"""Image analysis module for detecting and describing objects via LLM."""

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from loguru import logger

from .parser import ImageAnalystPrompt
from .processor.image_processor import ImageProcessor


class ImageAnalysis:
    """Analyzes images to detect and describe objects using an LLM.

    Supports both single-image and batch-directory processing with optional
    multithreaded execution.

    Args:
        config: LLM client configuration dictionary.
        out_dir: Base output directory for analysis results.
        is_debug: Enables debug mode (single-threaded, limited files).
        max_num: Maximum number of images to process. None for unlimited.
    """

    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
    USER_PROMPT = "请分析这张图片并给出回答"

    def __init__(
        self,
        config: dict,
        out_dir: str,
        is_debug: bool = False,
        max_num: int = None,
    ):
        self.image_processor = ImageProcessor()
        self.llm = ChatOpenAI(**config)
        self.image_analyst = ImageAnalystPrompt(self.llm)
        self.output_dir: Path = Path(out_dir) / "image_analysis"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.is_debug = is_debug
        self.max_num = max_num

    def save_info(
        self, target_file: Path, img_file: Path, img_analyst: dict
    ) -> dict:
        """Saves analysis results for a single image to a JSON file.

        Args:
            target_file: Path to write the JSON output.
            img_file: Path to the source image.
            img_analyst: Analysis result dictionary.

        Returns:
            A dictionary containing the image path and analysis results.
        """
        logger.info(f"Processing image: {img_file}")
        result = {"img_path": str(img_file), "image_analysis": img_analyst}
        target_file.write_text(
            json.dumps(result, ensure_ascii=False, indent=4), encoding="utf-8"
        )
        logger.info(f"Analysis saved to: {target_file}")
        return result

    def _process_file(self, image_path: Path) -> dict | None:
        """Processes a single image file through the analysis pipeline.

        Loads the image, encodes it as base64, sends it to the LLM for
        analysis, and caches the result. Returns cached results if the
        output file already exists.

        Args:
            image_path: Path to the image file.

        Returns:
            A dictionary with analysis results and base64 data, or None
            on error.
        """
        try:
            src_img, _, _ = self.image_processor.load_image(image_path)
            image_base64 = self.image_processor.get_base64(src_img)
            image_info = HumanMessage(
                role="user",
                content=[
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/webp;base64,{image_base64}",
                        },
                    },
                    {
                        "type": "text",
                        "text": ImageAnalysis.USER_PROMPT,
                    },
                ],
            )
            target_file = self.output_dir / f"{image_path.stem}.json"
            if target_file.exists():
                ret = json.loads(
                    target_file.read_text(encoding="utf-8")
                )
            else:
                img_analyst = self.image_analyst.run(
                    image_info, image_path.name
                ).model_dump()
                ret = self.save_info(target_file, image_path, img_analyst)
            ret["image_base64"] = image_base64
            return ret
        except Exception as e:
            logger.error(f"Error processing image {image_path}: {e}")
            return None

    def run(self, image_path: Path) -> dict:
        """Processes a single image or all images in a directory.

        Args:
            image_path: Path to an image file or directory of images.

        Returns:
            A dictionary mapping filenames (without extension) to their
            analysis results.

        Raises:
            FileNotFoundError: If the path does not exist.
        """
        image_path = Path(image_path)
        if not image_path.exists():
            logger.error(f"Image path does not exist: {image_path}")
            raise FileNotFoundError(
                f"Image path not found: {image_path}"
            )

        paths = (
            list(image_path.iterdir())
            if image_path.is_dir()
            else [image_path]
        )
        valid_files = [
            f
            for f in paths
            if f.is_file() and f.suffix.lower() in self.IMAGE_EXTS
        ]
        valid_files = (
            valid_files[: self.max_num] if self.max_num else valid_files
        )

        results = {}
        if self.is_debug:
            valid_files = valid_files[:2]
            for file in valid_files:
                res = self._process_file(file)
                if res:
                    results[file.stem] = res
            return results

        max_workers = min(os.cpu_count() or 16, len(valid_files))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_file = {
                executor.submit(self._process_file, f): f
                for f in valid_files
            }
            for future in as_completed(future_to_file):
                file = future_to_file[future]
                res = future.result()
                if res:
                    results[file.stem] = res
        return results
