import uuid
import asyncio
import logging
from io import BytesIO
from datetime import datetime

from fastapi import APIRouter, File, UploadFile, HTTPException, Depends, Response
from typing import Annotated, List, Optional
from PIL import Image

from api.dependencies import get_gemini_client, get_image_processor, GeminiClient
from services.image_service import ImageProcessor
from services.data_service import parse_receipt_data, save_to_csv, get_all_records
from config import OUTPUT_PATH

logger = logging.getLogger(__name__)

router = APIRouter()

# ---------------------------------------------------------------------------
# Accepted MIME types
# ---------------------------------------------------------------------------
ACCEPTED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/tiff", "image/bmp"}
ACCEPTED_PDF_TYPE = "application/pdf"

# ---------------------------------------------------------------------------
# System prompt — Arabic-first, bilingual receipt OCR
# ---------------------------------------------------------------------------
OCR_SYSTEM_PROMPT = (
    "You are a specialized OCR parser for Saudi Arabian receipts and stc contracts. "
    "Extract all data into a single, flattened JSON object following the rules below.\n\n"

    "RULES:\n"
    "1. LANGUAGE: Copy values exactly as printed (Arabic or English). Strip field labels "
    "   (e.g. remove 'Name:' or 'الاسم:' — keep only the value).\n"
    "2. DATES & TIMES: Normalize dates to YYYY-MM-DD. Extract time as HH:MM or HH:MM:SS if present.\n"
    "3. NUMBERS: 'total', 'subtotal', 'tax', 'discount', and all item prices must be "
    "   clean floats read directly from the document — do NOT calculate or infer them. "
    "   If a value is not printed, use null.\n"
    "4. TAX NUMBER: Extract the 15-digit VAT number. "
    "   If not found or uncertain, use null — do not guess.\n"
    "5. CURRENCY: Extract the currency symbol or code as printed (e.g. 'SAR', 'ر.س'). "
    "   Default to 'SAR' only if no currency is visible anywhere on the document.\n"
    "6. DUPLICATE FIELDS: If a field appears more than once (e.g. two totals), "
    "   prefer the value closest to the bottom of the receipt.\n"
    "7. CONSOLIDATION: If the input spans multiple pages, merge everything into ONE JSON object. "
    "   Combine all items into a single 'items' array. Do not repeat header fields.\n"
    "8. MISSING FIELDS: Every key in the schema must appear in the output. "
    "   Use null for anything not found — never omit a key.\n\n"

    "OUTPUT SCHEMA:\n"
    "{\n"
    "  \"store_name\": \"Full legal name as printed (Arabic or English)\",\n"
    "  \"store_address\": \"Physical address, or null\",\n"
    "  \"invoice_number\": \"Invoice/Order number (رقم الفاتورة / Order Number), or null\",\n"
    "  \"tax_number\": \"15-digit VAT number starting with 3, or null\",\n"
    "  \"reference_number\": \"Reference number if present, or null\",\n"
    "  \"client_name\": \"Full customer name as printed, or null\",\n"
    "  \"sales_person\": \"Salesperson name, or null\",\n"
    "  \"branch\": \"Branch name or location, or null\",\n"
    "  \"date\": \"YYYY-MM-DD, or null\",\n"
    "  \"time\": \"HH:MM or HH:MM:SS, or null\",\n"
    "  \"cashier\": \"Cashier name or ID, or null\",\n"
    "  \"payment_method\": \"e.g. Cash, Visa, mada — as printed, or null\",\n"
    "  \"currency\": \"Currency code or symbol as printed, default SAR\",\n"
    "  \"mobile\": \"Customer mobile number, or null\",\n"
    "  \"cr_number\": \"National ID or CR number, or null\",\n"
    "  \"subtotal\": float or null,\n"
    "  \"tax\": float or null,\n"
    "  \"discount\": float or null,\n"
    "  \"total\": float or null,\n"
    "  \"items\": [\n"
    "    {\n"
    "      \"description\": \"Item name and specs as printed\",\n"
    "      \"quantity\": number or null,\n"
    "      \"unit_price\": float or null,\n"
    "      \"tax_rate\": percentage as a number (e.g. 15 for 15%%) or null,\n"
    "      \"tax_amount\": float or null,\n"
    "      \"total\": float as printed on this line or null\n"
    "    }\n"
    "  ]\n"
    "}\n\n"

    "Output ONLY the raw JSON. No markdown fences, no commentary, no extra keys."
)


def _open_image(file_bytes: bytes) -> Image.Image:
    """Open raw bytes as a PIL RGB image."""
    return Image.open(BytesIO(file_bytes)).convert("RGB")


def _is_pdf(content_type: str, filename: str) -> bool:
    return (
        content_type == ACCEPTED_PDF_TYPE
        or (filename or "").lower().endswith(".pdf")
    )


def _is_image(content_type: str) -> bool:
    return content_type in ACCEPTED_IMAGE_TYPES or content_type.startswith("image/")


async def _maybe_preprocess_thermal(
    img: Image.Image,
    processor: ImageProcessor | None,
) -> tuple[Image.Image, bool]:
    """
    If the image looks like a camera-captured thermal receipt AND the ONNX
    processor is available, run perspective correction and return the
    deskewed image.  Otherwise return the image unchanged.

    Returns:
        (image, was_preprocessed)
    """
    if processor is None:
        logger.debug("[ThermalDetect] ImageProcessor not available — skipping detection.")
        return img, False

    is_thermal = await asyncio.to_thread(processor.is_camera_thermal_receipt, img)

    if not is_thermal:
        logger.info("[ThermalDetect] Image does not appear to be a camera-captured thermal receipt — skipping ONNX preprocessing.")
        return img, False

    logger.info("[ThermalDetect] Thermal receipt detected — running OpenCV crop then ONNX perspective correction.")
    try:
        cropped = await asyncio.to_thread(processor.crop_thermal_receipt, img)
        corrected = await asyncio.to_thread(processor.process, cropped)
        return corrected, True
    except Exception as e:
        logger.warning(f"[ThermalDetect] Preprocessing failed ({e}) — falling back to original image.")
        return img, False


async def _images_from_upload(
    file_bytes: bytes,
    content_type: str,
    filename: str,
    client: GeminiClient,
    processor: ImageProcessor | None,
) -> tuple[list[Image.Image], list[bool]]:
    """
    Convert the uploaded file into a list of PIL images and a parallel list
    of booleans indicating which pages were ONNX-preprocessed.

    PDFs are rasterised page-by-page; images are returned as a single-element
    list.  Thermal detection + correction is applied only to camera images
    (not PDFs — those are already clean rasterised pages).
    """
    if _is_pdf(content_type, filename):
        images = await asyncio.to_thread(client.pdf_to_images, file_bytes)
        if not images:
            raise ValueError("PDF produced no renderable pages.")
        # PDFs are digitally rendered — no perspective distortion expected.
        return images, [False] * len(images)

    elif _is_image(content_type):
        img = await asyncio.to_thread(_open_image, file_bytes)
        img, preprocessed = await _maybe_preprocess_thermal(img, processor)
        return [img], [preprocessed]

    else:
        raise ValueError(
            f"Unsupported file type '{content_type}'. "
            "Please upload a JPEG, PNG, WebP, or PDF file."
        )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/extract/")
async def extract_receipt(
    file: UploadFile = File(...),
    client: GeminiClient = Depends(get_gemini_client),
    processor: ImageProcessor | None = Depends(get_image_processor),
):
    """
    Receive a receipt image (JPEG/PNG/WebP) or PDF, run OCR, and return
    structured receipt data.

    Pipeline:
      1. Decode file → list of PIL images (PDFs rasterised page-by-page)
      1a. [Images only] Detect if camera-captured thermal receipt →
          if yes, run ONNX perspective correction before OCR
      2. For each page image: run Gemini OCR → raw text per page
      3. Concatenate all pages' raw text
      4. Parse and extract structured fields
      5. Persist to CSV log
    """
    content_type = file.content_type or ""
    filename = file.filename or ""

    if not (_is_pdf(content_type, filename) or _is_image(content_type)):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{content_type}'. "
                "Accepted formats: JPEG, PNG, WebP, TIFF, BMP, PDF."
            ),
        )

    file_bytes = await file.read()

    # 1. Decode to page images (+ thermal detection/correction for camera images)
    try:
        page_images, onnx_flags = await _images_from_upload(
            file_bytes, content_type, filename, client, processor
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"File decoding failed: {e}")
        raise HTTPException(status_code=500, detail=f"File decoding failed: {e}")

    onnx_applied = any(onnx_flags)
    if onnx_applied:
        logger.info("[Pipeline] ONNX perspective correction was applied to this upload.")

    # 2. OCR every page
    try:
        page_texts = await client.extract_text(
            page_images, system_prompt=OCR_SYSTEM_PROMPT
        )
        if not page_texts:
            raise ValueError("No OCR results returned from model.")
    except Exception as e:
        logger.error(f"Gemini OCR failed: {e}")
        raise HTTPException(status_code=500, detail=f"Gemini OCR failed: {e}")

    # 3. Merge multi-page text with a clear page separator
    combined_raw = "\n\n--- PAGE BREAK ---\n\n".join(
        t for t in page_texts if t
    )
    if not combined_raw.strip():
        raise HTTPException(status_code=422, detail="Model returned no text from the uploaded file.")

    # 4 & 5. Parse structured fields and persist
    try:
        raw_ocr, extracted_data = parse_receipt_data(combined_raw)
    except Exception as e:
        logger.error(f"Data parsing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Data parsing failed: {e}")

    # 6. Persist
    scan_id = str(uuid.uuid4())
    current_time = datetime.now().isoformat()
    save_status = await asyncio.to_thread(
        save_to_csv, scan_id, current_time, filename, raw_ocr, extracted_data
    )

    # Save preprocessed images if ONNX preprocessing was applied
    saved_preprocessed_paths = []
    if onnx_applied:
        try:
            import os
            for idx, (img, applied) in enumerate(zip(page_images, onnx_flags)):
                if applied:
                    preprocessed_filename = f"preprocessed_{scan_id}_page_{idx + 1}.jpg"
                    preprocessed_path = os.path.join(OUTPUT_PATH, preprocessed_filename)
                    # Save image inside thread pool to avoid blocking the event loop
                    await asyncio.to_thread(img.save, preprocessed_path, "JPEG")
                    saved_preprocessed_paths.append(preprocessed_filename)
                    logger.info(f"Saved preprocessed image to {preprocessed_path}")
        except Exception as save_err:
            logger.error(f"Failed to save preprocessed image: {save_err}")

    return {
        "scan_id":              scan_id,
        "filename":             filename,
        "raw_ocr":              raw_ocr,
        "extracted_data":       extracted_data,
        "timestamp":            current_time,
        "csv_save_status":      save_status,
        "onnx_preprocessing":   onnx_applied,   # handy for debugging / auditing
        "preprocessed_images":  saved_preprocessed_paths if onnx_applied else None,
    }


@router.post(
    "/extract-batch/",
    openapi_extra={
        "requestBody": {
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "files": {
                                "type": "array",
                                "items": {"type": "string", "format": "binary"},
                                "description": "Upload 1–20 receipt images or PDFs at once.",
                            }
                        },
                        "required": ["files"],
                    },
                    "encoding": {"files": {"style": "form", "explode": True}},
                }
            },
            "required": True,
        }
    },
)
async def extract_receipt_batch(
    files: List[UploadFile] = File(...),
    client: GeminiClient = Depends(get_gemini_client),
    processor: ImageProcessor | None = Depends(get_image_processor),
):
    
    MAX_FILES = 20
    if not files:
        raise HTTPException(status_code=400, detail="No files were uploaded.")
    if len(files) > MAX_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files: received {len(files)}, maximum allowed is {MAX_FILES}.",
        )

    async def _process_one(file: UploadFile) -> dict:
        content_type = file.content_type or ""
        filename = file.filename or ""

        if not (_is_pdf(content_type, filename) or _is_image(content_type)):
            return {
                "status": "error",
                "filename": filename,
                "error": (
                    f"Unsupported file type '{content_type}'. "
                    "Accepted formats: JPEG, PNG, WebP, TIFF, BMP, PDF."
                ),
            }

        try:
            file_bytes = await file.read()

            # 1. Decode to page images (+ thermal detection/correction)
            page_images, onnx_flags = await _images_from_upload(
                file_bytes, content_type, filename, client, processor
            )

            onnx_applied = any(onnx_flags)
            if onnx_applied:
                logger.info(f"[Batch] ONNX perspective correction applied to '{filename}'.")

            # 2. OCR every page
            page_texts = await client.extract_text(
                page_images, system_prompt=OCR_SYSTEM_PROMPT
            )
            if not page_texts:
                raise ValueError("No OCR results returned from model.")

            # 3. Merge multi-page text
            combined_raw = "\n\n--- PAGE BREAK ---\n\n".join(
                t for t in page_texts if t
            )
            if not combined_raw.strip():
                raise ValueError("Model returned no text from the uploaded file.")

            # 4. Parse structured fields
            raw_ocr, extracted_data = parse_receipt_data(combined_raw)

            # 5. Persist to CSV
            scan_id = str(uuid.uuid4())
            current_time = datetime.now().isoformat()
            save_status = await asyncio.to_thread(
                save_to_csv, scan_id, current_time, filename, raw_ocr, extracted_data
            )

            # 6. Optionally save preprocessed images
            saved_preprocessed_paths = []
            if onnx_applied:
                try:
                    import os
                    for idx, (img, applied) in enumerate(zip(page_images, onnx_flags)):
                        if applied:
                            preprocessed_filename = f"preprocessed_{scan_id}_page_{idx + 1}.jpg"
                            preprocessed_path = os.path.join(OUTPUT_PATH, preprocessed_filename)
                            await asyncio.to_thread(img.save, preprocessed_path, "JPEG")
                            saved_preprocessed_paths.append(preprocessed_filename)
                            logger.info(f"Saved preprocessed image to {preprocessed_path}")
                except Exception as save_err:
                    logger.error(f"Failed to save preprocessed image for '{filename}': {save_err}")

            return {
                "status":               "success",
                "scan_id":              scan_id,
                "filename":             filename,
                "raw_ocr":              raw_ocr,
                "extracted_data":       extracted_data,
                "timestamp":            current_time,
                "csv_save_status":      save_status,
                "onnx_preprocessing":   onnx_applied,
                "preprocessed_images":  saved_preprocessed_paths if onnx_applied else None,
            }

        except Exception as e:
            logger.error(f"[Batch] Failed to process '{filename}': {e}")
            return {
                "status":   "error",
                "filename": filename,
                "error":    str(e),
            }

    # Run all files concurrently
    results = await asyncio.gather(*(_process_one(f) for f in files))

    successful = sum(1 for r in results if r["status"] == "success")
    failed     = len(results) - successful

    return {
        "total":      len(results),
        "successful": successful,
        "failed":     failed,
        "results":    list(results),
    }



@router.get("/records/")
def get_records():
    """Return all saved extraction records from the CSV log."""
    try:
        records = get_all_records()
        return {"records": records}
    except Exception as e:
        logger.error(f"Failed to retrieve records: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve records.")