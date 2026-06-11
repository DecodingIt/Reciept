import os
import csv
import json
import logging
from threading import Lock
from config import CSV_LOG_FILE

logger = logging.getLogger(__name__)
csv_lock = Lock()


# ---------------------------------------------------------------------------
# Blank receipt schema  (used as fallback / merge base)
# ---------------------------------------------------------------------------

def _blank_receipt() -> dict:
    return {
        "store_name":        None,
        "store_address":     None,
        "invoice_number":    None,
        "tax_number":        None,
        "reference_number":  None,
        "client_name":       None,
        "sales_person":      None,
        "branch":            None,
        "date":              None,
        "time":              None,
        "cashier":           None,
        "payment_method":    None,
        "currency":          None,
        "mobile":            None,
        "cr_number":         None,
        "subtotal":          None,
        "tax":               None,
        "discount":          None,
        "total":             None,
        "items":             [],
        "products_purchased": [],
    }


# ---------------------------------------------------------------------------
# JSON extraction helpers
# ---------------------------------------------------------------------------

def _extract_json_block(text: str) -> str:
    """
    Pull the first {...} block out of a string that may contain markdown
    fences or surrounding prose.  Falls back to the raw text if none found.
    """
    # Strip ```json ... ``` fences
    import re
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)

    # Grab the outermost { ... }
    start = text.find("{")
    if start != -1:
        depth, end = 0, -1
        for i, ch in enumerate(text[start:], start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end != -1:
            return text[start: end + 1]

    return text  # give up and let json.loads raise


def _normalise_value(v):
    """Convert empty strings / 'N/A' / 'null' strings to None."""
    if v is None:
        return None
    if isinstance(v, str):
        stripped = v.strip()
        if stripped.lower() in ("n/a", "null", "none", "–", "-", ""):
            return None
        return stripped
    return v


def _parse_llm_json(raw_output: str) -> dict:
    """
    Parse the JSON the LLM returned and map it onto our canonical schema.
    Any field the model didn't populate stays None.
    """
    result = _blank_receipt()

    try:
        json_str = _extract_json_block(raw_output)
        llm = json.loads(json_str)
    except (json.JSONDecodeError, ValueError) as exc:
        logger.warning(f"Could not parse LLM output as JSON: {exc}")
        logger.debug(f"Raw output was:\n{raw_output[:1000]}")
        return result

    # ---- Direct field mapping ---------------------------------------------
    # The model is prompted to use these exact keys; extend the mapping if
    # you ever rename a field in the prompt.
    field_map = {
        "store_name":       ("store_name",),
        "store_address":    ("store_address", "address"),
        "invoice_number":   ("invoice_number",),
        "tax_number":       ("tax_number", "vat_number", "vat_registration_number"),
        "reference_number": ("reference_number", "ref_number"),
        "client_name":      ("client_name", "customer_name"),
        "sales_person":     ("sales_person", "salesperson"),
        "branch":           ("branch",),
        "date":             ("date", "invoice_date"),
        "time":             ("time", "invoice_time"),
        "cashier":          ("cashier",),
        "payment_method":   ("payment_method",),
        "currency":         ("currency",),
        "mobile":           ("mobile", "phone", "telephone"),
        "cr_number":        ("cr_number", "commercial_registration"),
        "subtotal":         ("subtotal", "sub_total", "amount_before_tax"),
        "tax":              ("tax", "vat", "tax_amount", "vat_amount"),
        "discount":         ("discount",),
        "total":            ("total", "grand_total", "total_amount"),
    }

    for our_key, llm_keys in field_map.items():
        for lk in llm_keys:
            if lk in llm:
                result[our_key] = _normalise_value(llm[lk])
                break

    # ---- Items ------------------------------------------------------------
    raw_items = llm.get("items", llm.get("line_items", []))
    if isinstance(raw_items, list):
        parsed_items = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            parsed_items.append({
                "description": _normalise_value(
                    item.get("description") or item.get("name") or item.get("item")
                ),
                "quantity":   _normalise_value(item.get("quantity") or item.get("qty")),
                "unit_price": _normalise_value(item.get("unit_price") or item.get("price")),
                "tax_rate":   _normalise_value(item.get("tax_rate")),
                "tax_amount": _normalise_value(item.get("tax_amount")),
                "total":      _normalise_value(item.get("total") or item.get("total_price") or item.get("line_total")),
            })
        result["items"] = parsed_items
        result["products_purchased"] = [
            it["description"] for it in parsed_items if it.get("description")
        ]

    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_receipt_data(raw_model_output: str) -> tuple[str, dict]:
    """
    Entry point called by the API layer.

    Returns:
        raw_model_output  – the model's raw text (stored as-is for auditing)
        extracted         – the parsed, schema-conformant dict

    Raises:
        ValueError if the model returned nothing at all (so the API layer
        can return a meaningful 422 instead of a silent all-null record).
    """
    if not raw_model_output or not raw_model_output.strip():
        raise ValueError(
            "Model returned empty output. Check vLLM server logs for "
            "finish_reason, context-length errors, or vision config issues."
        )

    extracted = _parse_llm_json(raw_model_output)
    logger.info(f"[Parse] Extracted fields:\n{json.dumps(extracted, ensure_ascii=False, indent=2)}")
    return raw_model_output, extracted


# ---------------------------------------------------------------------------
# CSV persistence  (unchanged from original)
# ---------------------------------------------------------------------------

def save_to_csv(
    scan_id: str, timestamp: str, filename: str,
    raw_ocr: str, data: dict
) -> str:
    def _v(key, default="N/A"):
        val = data.get(key)
        return val if val is not None else default

    try:
        with csv_lock:
            file_exists = os.path.isfile(CSV_LOG_FILE)
            with open(CSV_LOG_FILE, mode='a', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow([
                        "Scan ID", "Timestamp", "Filename", "Raw OCR",
                        "Store Name", "Store Address", "Invoice Number",
                        "Tax Number", "Reference Number", "Client Name",
                        "Sales Person", "Branch", "Date", "Time",
                        "Cashier", "Payment Method", "Currency", "Mobile",
                        "CR Number", "Subtotal", "Tax", "Discount", "Total",
                        "Items", "Products Purchased",
                    ])
                writer.writerow([
                    scan_id, timestamp, filename, raw_ocr,
                    _v("store_name"),       _v("store_address"),
                    _v("invoice_number"),   _v("tax_number"),
                    _v("reference_number"), _v("client_name"),
                    _v("sales_person"),     _v("branch"),
                    _v("date"),             _v("time"),
                    _v("cashier"),          _v("payment_method"),
                    _v("currency"),         _v("mobile"),
                    _v("cr_number"),        _v("subtotal"),
                    _v("tax"),              _v("discount"),
                    _v("total"),
                    json.dumps(data.get("items", []), ensure_ascii=False),
                    json.dumps(data.get("products_purchased", []), ensure_ascii=False),
                ])
                f.flush()
                os.fsync(f.fileno())
        return "Success"
    except Exception as e:
        logger.error(f"CSV save failed: {e}")
        return f"FAILED: {e}"


def get_all_records() -> list:
    try:
        with csv_lock:
            if not os.path.isfile(CSV_LOG_FILE):
                return []
            with open(CSV_LOG_FILE, mode='r', encoding='utf-8-sig') as f:
                records = list(csv.DictReader(f))
        return records
    except Exception as e:
        logger.error(f"CSV read failed: {e}")
        raise