import os

# Output Data Path
OUTPUT_PATH = os.getenv("OUTPUT_PATH", "/app/data")
os.makedirs(OUTPUT_PATH, exist_ok=True)
CSV_LOG_FILE = os.path.join(OUTPUT_PATH, "receipt_extractions_log.csv")

# Gemini API Settings
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyDzBppFLacDlCVYjup-jQAzZM5sB2EYBwo")
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-3.1-flash-lite-preview") # Use flash for speed/cost

# ONNX Model Settings
ONNX_MODEL_PATH = os.getenv("ONNX_MODEL_PATH", "models/corner_detector.onnx")

# PDF rendering DPI
PDF_RENDER_DPI = int(os.getenv("PDF_RENDER_DPI", "250"))