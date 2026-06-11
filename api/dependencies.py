import logging
from services.gemini_service import GeminiClient
from services.image_service import ImageProcessor
from config import GEMINI_API_KEY, MODEL_NAME, ONNX_MODEL_PATH

logger = logging.getLogger(__name__)

gemini_client = GeminiClient(api_key=GEMINI_API_KEY, model_name=MODEL_NAME)

_image_processor: ImageProcessor | None = None

def get_gemini_client() -> GeminiClient:
    return gemini_client

def get_image_processor() -> ImageProcessor | None:
    global _image_processor
    if _image_processor is None:
        try:
            _image_processor = ImageProcessor(model_path=ONNX_MODEL_PATH)
        except FileNotFoundError:
            logger.warning("ONNX model not found.")
    return _image_processor