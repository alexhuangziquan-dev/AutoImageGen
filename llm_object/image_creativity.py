"""Creative editing suggestion generation for analyzed images."""

import json
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from loguru import logger

from .models import ResponseMethod
from .parser import ImageStylistPrompt
from .processor.image_processor import ImageProcessor


class ImageCreativity:
    """Generates creative editing suggestions for previously analyzed images.

    Takes image analysis results and produces actionable editing ideas
    using an LLM with knowledge of available editing methods.

    Args:
        config: LLM client configuration dictionary.
        out_dir: Base output directory for creativity results.
        is_debug: Enables debug mode.
        max_num: Maximum number of images to process.
    """

    def __init__(
        self,
        config: dict,
        out_dir: str,
        is_debug: bool = False,
        max_num: int = None,
    ):
        self.image_processor = ImageProcessor()
        self.llm = ChatOpenAI(**config)
        self.image_stylist = ImageStylistPrompt(self.llm)
        self.name = "image_creativity"
        self.output_dir: Path = Path(out_dir) / self.name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.is_debug = is_debug
        self.max_num = max_num

    def save_info(
        self, target_file: Path, img_file: Path, content: dict
    ) -> dict:
        """Saves creativity results for a single image to a JSON file.

        Args:
            target_file: Path to write the JSON output.
            img_file: Path to the source image.
            content: Creative suggestion content dictionary.

        Returns:
            A dictionary containing the image path and suggestions.
        """
        logger.info(f"Processing image: {img_file}")
        result = {"img_path": str(img_file), self.name: content}
        target_file.write_text(
            json.dumps(result, ensure_ascii=False, indent=4), encoding="utf-8"
        )
        logger.info(f"Results saved to: {target_file}")
        return result

    def load_image_data(
        self,
        image_path: Path,
        image_info: str,
        image_base64: str = None,
    ) -> HumanMessage:
        """Constructs an LLM-ready message with image and analysis data.

        Args:
            image_path: Path to the source image.
            image_info: Analysis information string for the image.
            image_base64: Pre-encoded base64 string, or None to load fresh.

        Returns:
            A HumanMessage containing the image and analysis context.
        """
        if image_base64 is not None:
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
                    "text": str(image_info),
                },
            ],
        )
        return image_info

    def _process_file(
        self, img_path: Path, image_analysis: dict, image_base64: str
    ) -> dict | None:
        """Generates creative suggestions for a single image.

        Args:
            img_path: Path to the source image.
            image_analysis: Analysis results containing detected objects.
            image_base64: Base64-encoded image data.

        Returns:
            A dictionary with editing suggestions, or None on error.
        """
        try:
            img_path = Path(img_path)
            image_data = self.load_image_data(
                img_path, image_analysis["objects"], image_base64
            )
            img_analyst: ResponseMethod = self.image_stylist.run(
                image_data, img_path.name
            ).model_dump()
            res = {
                obj["label"]: [obj["caption"]]
                for obj in image_analysis["objects"]
            }

            ret = []
            for info in img_analyst["objects"]:
                label = info["edit_target"]
                if res.get(label) is None:
                    logger.warning(
                        f"No analysis result found for label: {label}"
                    )
                    continue
                info["target_caption"] = res[label][0]
                ret.append(info)
            return {"objects": ret}
        except Exception as e:
            logger.error(f"Error processing image {img_path}: {e}")
            return None

    def run(self, image_info: dict) -> dict:
        """Generates creative suggestions for all analyzed images.

        Skips images whose output files already exist (caching).

        Args:
            image_info: Dictionary mapping image names to their analysis
                results (must include img_path, image_analysis, image_base64).

        Returns:
            A dictionary mapping image names to combined analysis and
            creativity results.
        """
        res = {}
        for name, info in image_info.items():
            target_file = self.output_dir / f"{name}.json"
            if target_file.exists():
                ret = json.loads(target_file.read_text(encoding="utf-8"))
            else:
                ret = self._process_file(**info)
                if ret is None:
                    continue
                self.save_info(target_file, info["img_path"], ret)
            ret.update(info)
            res[name] = ret
        return res
