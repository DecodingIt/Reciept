import asyncio
import logging
from typing import List
from PIL import Image
import pypdfium2 as pdfium
from google import genai

logger = logging.getLogger(__name__)

class GeminiClient:
    def __init__(self, api_key: str, model_name: str):
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name

    async def extract_text(self, images: List[Image.Image], system_prompt: str = "") -> List[str]:
        if not images:
            return []

        async def _process_page(img: Image.Image):
            try:
                response = await self.client.aio.models.generate_content(
                    model=self.model_name,
                    contents=[system_prompt, img]
                )
                return response.text
            except Exception as e:
                logger.error(f"Gemini API error: {e}")
                return ""

        return await asyncio.gather(*(_process_page(img) for img in images))

    @staticmethod
    def pdf_to_images(pdf_bytes: bytes, dpi: int = 200) -> List[Image.Image]:
        pdf = pdfium.PdfDocument(pdf_bytes)
        scale = dpi / 72
        return [page.render(scale=scale).to_pil() for page in pdf]