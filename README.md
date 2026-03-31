# AutoImageGen

An LLM-powered pipeline for automated image analysis, creative editing suggestion generation, and image editing execution. Built on LangChain and OpenAI-compatible APIs.

## Overview

AutoImageGen processes images through a three-stage pipeline:

1. **Image Analysis** -- Detects and describes objects in an image using an LLM with vision capabilities, producing structured JSON output with labels and referential descriptions.
2. **Creative Suggestion Generation** -- Takes analysis results and generates actionable editing suggestions (e.g., recoloring, resizing, moving, removing, generating, or dragging objects) grounded in available editing methods.
3. **Image Editing Execution** -- Applies the generated editing instructions through an LLM image editing endpoint and saves the results.

## Project Structure

```
AutoImageGen/
├── main.py                          # Pipeline entry point
├── auto_editor.py                   # Standalone object recognition module
├── demo.py                          # Quick demo for image editing API
├── test_api.py                      # CLI tool for image captioning
├── config/
│   ├── config.py                    # Singleton configuration loader
│   ├── logger_setup.py              # Loguru logging configuration
│   └── .env_*                       # Environment variable files
├── llm_object/
│   ├── image_analysis.py            # Stage 1: Image analysis
│   ├── image_creativity.py          # Stage 2: Creative suggestions
│   ├── image_editor.py              # Stage 3: Edit execution
│   ├── pipeline.py                  # End-to-end orchestration
│   ├── utils.py                     # JSON I/O and visualization utilities
│   ├── models/
│   │   ├── object_model.py          # Object detection response models
│   │   ├── method_model.py          # Editing method response models
│   │   ├── editing_method_enum.py   # Dynamic editing method registry
│   │   └── modification/            # Per-method Pydantic models
│   │       ├── base.py
│   │       ├── content_dragging.py
│   │       ├── object_generation.py
│   │       ├── object_moving.py
│   │       ├── object_recoloring.py
│   │       ├── object_removing.py
│   │       └── object_resizing.py
│   ├── parser/
│   │   ├── base_prompt.py           # Abstract parser with retry logic
│   │   ├── guidance_desc.py         # Guidance description parser
│   │   ├── image_analyst_prompt.py  # Image analysis prompt parser
│   │   ├── image_editor_prompt.py   # Image editing prompt parser
│   │   └── image_stylist_prompt.py  # Creative styling prompt parser
│   ├── processor/
│   │   ├── image_processor.py       # Image loading, encoding, masking
│   │   └── video_process.py         # Video keyframe extraction
│   └── prompts/                     # System prompt templates
├── resource/                        # Sample images and fonts
├── output/                          # Generated results
└── test/                            # Manual test scripts
```

## Requirements

- Python 3.10+
- An OpenAI-compatible API endpoint with vision and image editing support

## Installation

```bash
pip install -r requirement.txt
```

### Dependencies

- `langchain-core`, `langchain-openai` -- LLM orchestration and chat interface
- `openai` -- Direct API access for image editing
- `loguru` -- Structured logging
- `tqdm` -- Progress bars for batch processing
- `python-dotenv` -- Environment variable management
- `opencv-python` -- Video processing and image manipulation
- `pillow` -- Image loading, resizing, and annotation
- `numpy` -- Numerical operations for mask processing

## Configuration

Create an environment file in the `config/` directory (e.g., `config/.env_pro_aiskt`):

```
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=your_base_url
OPENAI_MODEL_NAME=your_model_name
```

The default configuration file is `config/.env_pro_aiskt`. To use a different file, modify the `Config` constructor argument in `config/__init__.py`.

## Usage

### Full Pipeline

```bash
python main.py
```

This runs all three stages sequentially on the configured input image:

1. Analyzes the image and saves object detection results to `output/image_analysis/`.
2. Generates creative editing suggestions and saves them to `output/image_creativity/`.
3. Executes the edits and saves results to `output/image_edit/`.

### Image Captioning CLI

```bash
python test_api.py --image_path path/to/image.jpg
```

### Video Keyframe Extraction

```python
from llm_object.processor.video_process import VideoKeyframeExtractor

extractor = VideoKeyframeExtractor("video.mp4", interval=0.5)
extractor.process_video(method="uniform", threshold=10.0, output_dir="keyframes")
```

Supported extraction methods: `content_change`, `uniform`, `brightness`.

## Editing Methods

The pipeline supports six editing operations, each backed by a Pydantic model:

| Method | Description |
|---|---|
| Object Moving | Relocate an object within the image |
| Object Recoloring | Change the color of an object |
| Object Resizing | Scale an object up or down |
| Object Removing | Remove an object from the scene |
| Object Generation | Add a new object to the image |
| Content Dragging | Drag and reposition content within the image |

## License

This project is provided as-is for research and educational purposes.
