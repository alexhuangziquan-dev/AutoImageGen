"""Image loading, resizing, encoding, and mask processing utilities."""

import base64
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont


class ImageProcessor:
    """Handles image loading, resizing, base64 encoding, and mask operations.

    Args:
        max_width: Maximum allowed image width. None means no constraint.
        max_height: Maximum allowed image height. None means no constraint.
        font_size: Font size for annotation drawing.
    """

    def __init__(self, max_width=None, max_height=None, font_size=40):
        self.max_width = max_width
        self.max_height = max_height
        self.font_path = "./resource/front/MSYH.TTC"
        self.font_size = font_size

    def resize_image(self, image: Image.Image) -> tuple[Image.Image, float]:
        """Resizes an image to fit within max_width and max_height.

        Maintains aspect ratio using the smaller scaling factor.

        Args:
            image: The PIL Image to resize.

        Returns:
            A tuple of (resized_image, scale_ratio). If no resizing is
            needed, scale_ratio is 1.
        """
        original_width, original_height = image.size

        if self.max_width is None and self.max_height is None:
            return image, 1

        if original_width <= self.max_width and original_height <= self.max_height:
            return image, 1

        width_ratio = self.max_width / original_width
        height_ratio = self.max_height / original_height
        scale_ratio = min(width_ratio, height_ratio)

        new_width = int(original_width * scale_ratio)
        new_height = int(original_height * scale_ratio)
        resized_image = image.resize(
            (new_width, new_height), Image.Resampling.LANCZOS
        )

        return resized_image, scale_ratio

    @staticmethod
    def is_url(path: str) -> bool:
        """Checks whether the given path is a valid URL.

        Args:
            path: The string to check.

        Returns:
            True if the path is a URL with both scheme and netloc.
        """
        try:
            result = urlparse(path)
            return all([result.scheme, result.netloc])
        except ValueError:
            return False

    def get_base64(self, image, format_info: str = "WEBP") -> str:
        """Encodes an image to a base64 string.

        Args:
            image: A PIL Image, numpy array, or file path.
            format_info: The image format for encoding (e.g. "WEBP", "PNG").

        Returns:
            Base64-encoded string of the image.
        """
        if isinstance(image, (str, Path)):
            image = self.load_image(image)[1]
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        with BytesIO() as buffered:
            image.save(buffered, format=format_info)
            return base64.b64encode(buffered.getvalue()).decode()

    def base64_to_image(self, b64_str: str) -> Image.Image:
        """Decodes a base64 string into a PIL Image.

        Args:
            b64_str: Base64-encoded image string, optionally with a data URI
                prefix.

        Returns:
            The decoded PIL Image.
        """
        b64_str = b64_str.split(",")[-1]
        data = base64.b64decode(b64_str)
        return Image.open(BytesIO(data))

    def load_image(
        self, image_file: Path, image_type: str = "RGB"
    ) -> tuple[Image.Image, Image.Image, float]:
        """Loads and preprocesses an image from a file path or URL.

        Args:
            image_file: Path to the image file or a URL string.
            image_type: Color mode for URL-loaded images (default "RGB").

        Returns:
            A tuple of (source_image, resized_image, scale_ratio).
        """
        image_file = Path(image_file)
        if self.is_url(str(image_file)):
            src_image = Image.open(
                requests.get(image_file, stream=True).raw
            ).convert(image_type)
        else:
            src_image = Image.open(image_file)
        trans_image, scale_ratio = self.resize_image(src_image)
        return src_image, trans_image, scale_ratio

    def process_mask(
        self, src_mask, target_mask, scale_ratio: float
    ) -> Image.Image:
        """Combines two masks and optionally rescales the result.

        For each pixel, the maximum value between the two masks is taken.

        Args:
            src_mask: Source mask image or file path.
            target_mask: Target mask image or file path.
            scale_ratio: Scaling factor to apply to the combined mask.

        Returns:
            The combined mask as a PIL Image.

        Raises:
            ValueError: If the two masks have different dimensions.
        """
        def read_mask(mask):
            if isinstance(mask, (str, Path)):
                return self.load_image(mask)[0]
            return mask

        src_mask_img = read_mask(src_mask)
        target_mask_img = read_mask(target_mask)

        if src_mask_img.shape != target_mask_img.shape:
            raise ValueError(
                "Source and target masks must have the same dimensions."
            )

        combined_mask = np.maximum(src_mask_img, target_mask_img)

        if scale_ratio != 1.0:
            new_size = (
                int(combined_mask.shape[1] * scale_ratio),
                int(combined_mask.shape[0] * scale_ratio),
            )
            combined_mask = cv2.resize(
                combined_mask, new_size, interpolation=cv2.INTER_NEAREST
            )

        return Image.fromarray(combined_mask)

    @staticmethod
    def combine_images(
        src_img: Image.Image, mask_img: Image.Image
    ) -> Image.Image:
        """Composites a source image using a binary mask.

        White mask regions retain the source; black regions become transparent.

        Args:
            src_img: The source RGB image.
            mask_img: A grayscale mask image (white = keep, black = remove).

        Returns:
            An RGBA image with transparency applied per the mask.
        """
        src_img = src_img.convert("RGBA")
        mask_img = mask_img.convert("L")

        mask_rgba = Image.new("L", mask_img.size)
        mask_rgba.putdata(
            [255 if pixel == 255 else 0 for pixel in mask_img.getdata()]
        )

        return Image.composite(
            src_img,
            Image.new("RGBA", src_img.size, (0, 0, 0, 0)),
            mask_rgba,
        )

    @staticmethod
    def get_dataset(dataset_dir: Path) -> list[Path]:
        """Collects all image files from a directory.

        Args:
            dataset_dir: Path to the dataset directory.

        Returns:
            A list of image file paths found in the directory.
        """
        dataset_dir = Path(dataset_dir)
        image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"]

        image_files = []
        for ext in image_extensions:
            image_files.extend(dataset_dir.glob(f"*{ext}"))
            image_files.extend(dataset_dir.glob(f"*{ext.upper()}"))
        return image_files

    @staticmethod
    def download_image(url: str, save_path: Path) -> None:
        """Downloads an image from a URL and saves it locally.

        Args:
            url: The image URL.
            save_path: Local path to save the downloaded image.
        """
        response = requests.get(url)
        if response.status_code == 200:
            with open(save_path, "wb") as f:
                f.write(response.content)
            print(f"Image downloaded and saved to {save_path}")
        else:
            print(f"Failed to download image from {url}")
