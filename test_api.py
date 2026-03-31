"""CLI tool for generating image descriptions via the Doubao Vision API."""

import argparse
import base64
import os
import time

from openai import OpenAI


def encode_image(image_path: str) -> str | None:
    """Encodes an image file to a base64 string.

    Args:
        image_path: Path to the image file.

    Returns:
        Base64-encoded string, or None on failure.
    """
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")
    except Exception as e:
        print(f"Image encoding error: {e}")
        return None


def call_openai_api(image_base64: str) -> str | None:
    """Calls the Doubao Vision API to generate an image description.

    Args:
        image_base64: Base64-encoded image data.

    Returns:
        The generated description string, or None on failure.
    """
    try:
        print("Calling OpenAI API...")
        client = OpenAI(
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            api_key="ccd8d4c8-2140-44dd-a82a-dec89b14ec5c",
        )
        response = client.chat.completions.create(
            model="doubao-vision-pro-32k-241028",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            },
                        },
                        {
                            "type": "text",
                            "text": "对图片进行自然语言描述，100字",
                        },
                    ],
                }
            ],
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"API call error: {e}")
        return None


def main():
    """Parses arguments, encodes the image, and prints the API response."""
    parser = argparse.ArgumentParser(
        description="Image caption generation tool"
    )
    parser.add_argument(
        "--image_path", type=str, required=True, help="Path to the image file"
    )
    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        print(f"Error: image file does not exist: {args.image_path}")
        return

    image_base64 = encode_image(args.image_path)
    if not image_base64:
        print("Failed to encode image")
        return

    start_time = time.time()
    caption = call_openai_api(image_base64)
    end_time = time.time()

    if caption:
        print("\n" + "=" * 50)
        print(f"Image description: {caption}")
        print(f"Processing time: {end_time - start_time:.2f}s")
        print("=" * 50)
    else:
        print("Failed to generate image description")


if __name__ == "__main__":
    main()
