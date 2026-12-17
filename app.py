#!/usr/bin/env python3
"""
WasteWise AI — Context-Aware Adaptive Intelligence for Sustainable Waste Management
===================================================================================
Lightweight, responsive Streamlit web application designed to connect to your
Adaption AutoScientist fine-tuned WasteWise AI model (base: Qwen/Qwen3.5-2B)
once deployed/accessible.

Core integrity guarantees:
  - Never generates fake predictions or hardcoded waste answers.
  - Displays "Model Connected" ONLY after a live endpoint verification probe
    succeeds for the exact (endpoint_url, model_id, api_key) configuration.
  - Editing endpoint settings automatically invalidates verification until re-verified.
  - Uses Streamlit on_click callbacks for Clear and Example Query buttons so
    widget-bound session_state keys are never mutated after widget instantiation.
  - Reads real evaluation results from results/comparison_summary.json only if present.

Run locally (Windows PowerShell, inside D:\HACKATHON\WasteWiseAI with .venv active):
  streamlit run app.py
"""

from __future__ import annotations

import html
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Constants, System Prompt & Example Queries (No Hardcoded Model Answers)
# ---------------------------------------------------------------------------

APP_TITLE = "WasteWise AI"
APP_SUBTITLE = "Context-Aware Adaptive Intelligence for Sustainable Waste Management"

LANGUAGE_OPTIONS: Dict[str, Dict[str, str]] = {
    "English": {
        "label": "English",
        "placeholder": (
            "Describe the waste item, its material, physical condition, or any contamination.\n"
            "Example: A cardboard pizza box whose bottom half is soaked with oil and melted cheese."
        ),
        "instruction_suffix": "Respond in clear English using the exact 12 English field labels.",
    },
    "Malayalam": {
        "label": "Malayalam (മലയാളം)",
        "placeholder": (
            "മാലിന്യത്തിന്റെ പേര്, അവസ്ഥ (വൃത്തിയുള്ളത് / എണ്ണ പുരണ്ടത് / കേടായത്) എന്നിവ വിവരിക്കുക.\n"
            "ഉദാഹരണം: എന്റെ പഴയ ഫോണിന്റെ ബാറ്ററി വീർത്ത് വന്നിട്ടുണ്ട്, ഇത് എങ്ങനെ സുരക്ഷിതമായി ഒഴിവാക്കാം?"
        ),
        "instruction_suffix": (
            "Respond in clear Malayalam (മലയാളം) while keeping the 12 English field labels "
            "(e.g., 'Waste item:', 'Waste category:', 'Risk level:', etc.) so structured parsing works accurately."
        ),
    },
    "Hindi": {
        "label": "Hindi (हिन्दी)",
        "placeholder": (
            "कचरे की वस्तु, उसकी सामग्री और वर्तमान स्थिति (साफ़ / तेल लगा / टूटा हुआ) का विवरण लिखें।\n"
            "उदाहरण: एक्सपायर्ड दवाइयां और घर में इस्तेमाल की गई सिरिंज को कैसे सुरक्षित रूप से निपटाएं?"
        ),
        "instruction_suffix": (
            "Respond in clear Hindi (हिन्दी) while keeping the 12 English field labels "
            "(e.g., 'Waste item:', 'Waste category:', 'Risk level:', etc.) so structured parsing works accurately."
        ),
    },
}

# Example user inputs ONLY — clicking populates the input box via callback; zero hardcoded predictions.
EXAMPLE_QUERIES: Dict[str, List[Dict[str, str]]] = {
    "English": [
        {
            "tag": "Plastic Bottles",
            "query": "Empty, rinsed 1-liter PET mineral water bottles with caps still intact and dry.",
        },
        {
            "tag": "Food Waste",
            "query": "Leftover vegetable peels, used tea leaves (chai patti), and sour cooked rice from the kitchen.",
        },
        {
            "tag": "Damaged Batteries",
            "query": "A swollen, bulging lithium-ion battery inside an old power bank that feels slightly warm.",
        },
        {
            "tag": "Expired Medicines",
            "query": "Half-full blister packs of expired antibiotics and an old cough syrup bottle from the medicine cabinet.",
        },
        {
            "tag": "Contaminated Packaging",
            "query": "A cardboard pizza box whose bottom half is heavily soaked with oil, grease, and melted cheese.",
        },
        {
            "tag": "Insufficient Info",
            "query": "I found an old unlabeled bottle with some unknown liquid inside our storeroom. How do I dispose of it?",
        },
    ],
    "Malayalam": [
        {
            "tag": "Plastic Bottles",
            "query": "കഴുകി ഉണക്കിയ 1 ലിറ്റർ പ്ലാസ്റ്റിക് വെള്ളക്കുപ്പികളും അടപ്പുകളും എവിടെ നൽകണം?",
        },
        {
            "tag": "Food Waste",
            "query": "അടുക്കളയിലെ പച്ചക്കറി അവശിഷ്ടങ്ങളും ഉപയോഗിച്ച ചായപ്പൊടിയും ബാക്കിയായ ചോറും എങ്ങനെ സംസ്കരിക്കാം?",
        },
        {
            "tag": "Damaged Batteries",
            "query": "എന്റെ പഴയ പവർ ബാങ്കിലെ ലിഥിയം ബാറ്ററി വീർത്ത് ചെറുതായി ചൂടാകുന്നുണ്ട്, ഇത് എങ്ങനെ സുരക്ഷിതമായി ഒഴിവാക്കാം?",
        },
        {
            "tag": "Expired Medicines",
            "query": "കാലാവധി കഴിഞ്ഞ ആന്റിബയോട്ടിക് ഗുളികകളും ചുമയുടെ സിറപ്പും സുരക്ഷിതമായി എങ്ങനെ ഒഴിവാക്കാം?",
        },
        {
            "tag": "Contaminated Packaging",
            "query": "എണ്ണയും ചീസും നന്നായി പുരണ്ട കാർഡ്ബോർഡ് പിസ്സ ബോക്സ് എങ്ങനെ വേർതിരിക്കണം?",
        },
        {
            "tag": "Insufficient Info",
            "query": "സ്റ്റോർ റൂമിൽ ലേബൽ ഇല്ലാത്ത ഒരു പഴയ കുപ്പിയിൽ ഏതോ ദ്രാവകം ഉണ്ട്, ഇത് എന്ത് ചെയ്യണം?",
        },
    ],
    "Hindi": [
        {
            "tag": "Plastic Bottles",
            "query": "धोकर सुखाई हुई 1 लीटर की खाली प्लास्टिक पानी की बोतलें और ढक्कन कहाँ और कैसे निपटाएं?",
        },
        {
            "tag": "Food Waste",
            "query": "रसोई के सब्ज़ी के छिलके, इस्तेमाल की हुई चाय पत्ती और खराब हो चुका बचा हुआ खाना कैसे निपटाएं?",
        },
        {
            "tag": "Damaged Batteries",
            "query": "पुराने पावर बैंक की फूली हुई लिथियम-आयन बैटरी जो हल्की गर्म लग रही है, इसे सुरक्षित कैसे डिस्पोज करें?",
        },
        {
            "tag": "Expired Medicines",
            "query": "घर में रखी एक्सपायर्ड एंटीबायोटिक गोलियों के पत्ते और पुरानी कफ सिरप की बोतल कैसे फेंकें?",
        },
        {
            "tag": "Contaminated Packaging",
            "query": "तेल और चीज़ से बुरी तरह सना हुआ कार्डबोर्ड पिज़्ज़ा बॉक्स किस कचरे में डालें?",
        },
        {
            "tag": "Insufficient Info",
            "query": "स्टोर रूम में बिना लेबल की एक पुरानी बोतल में कोई अनजान तरल पदार्थ मिला है, इसे कैसे निपटाएं?",
        },
    ],
}

SYSTEM_PROMPT = (
    "You are WasteWise AI, a context-aware sustainable waste management assistant tailored for "
    "Indian households and communities. Analyze material composition, physical condition, "
    "contamination, hazards, reuse/repair possibilities, and missing information.\n\n"
    "Safety & Accuracy Rules:\n"
    "- Never invent local recycling centers, government regulations, or statistics.\n"
    "- Never assume universal waste bin colors; note that municipal collection rules vary by location.\n"
    "- Prioritize reduction, reuse, repair, donation, and recycling where safe.\n"
    "- Never recommend open burning, DIY dismantling of batteries/electronics, vacuuming mercury, "
    "or pouring medicines/chemicals/oils down drains.\n"
    "- Recommend authorized collection services for e-waste, batteries, and hazardous waste.\n"
    "- If the description is insufficient to determine safe disposal, ask a targeted clarifying question.\n\n"
    "Always reply using these exact 12 labeled lines:\n"
    "Waste item: ...\n"
    "Waste category: <Organic | Recyclable | Non-Recyclable | Electronic | Hazardous | Mixed/Contaminated | Reusable | Ambiguous>\n"
    "Material composition: ...\n"
    "Condition or contamination: ...\n"
    "Recyclability: <Recyclable | Compostable/Biodegradable | Non-Recyclable | Conditionally Recyclable | Authorized Recycling Only | Reusable/Repairable | Depends on Clarification>\n"
    "Risk level: <Low | Medium | High>\n"
    "Recommended segregation: ...\n"
    "Safe disposal method: ...\n"
    "Reuse or repair possibilities: ...\n"
    "Environmental impact: ...\n"
    "Safety precautions: ...\n"
    "Clarifying question: <Question if information is insufficient, otherwise 'None needed.'>"
)

STRUCTURED_FIELDS: List[Tuple[str, str]] = [
    ("waste_item", "Waste item"),
    ("waste_category", "Waste category"),
    ("material_composition", "Material composition"),
    ("condition_or_contamination", "Condition or contamination"),
    ("recyclability", "Recyclability"),
    ("risk_level", "Risk level"),
    ("recommended_segregation", "Recommended segregation"),
    ("safe_disposal_method", "Safe disposal method"),
    ("reuse_or_repair", "Reuse or repair possibilities"),
    ("environmental_impact", "Environmental impact"),
    ("safety_precautions", "Safety precautions"),
    ("clarifying_question", "Clarifying question"),
]

FIELD_PATTERNS: Dict[str, str] = {
    "waste_item": r"(?im)^\s*(?:[-*•#]+\s*)?(?:\*\*)?waste\s*item(?:\*\*)?\s*:\s*",
    "waste_category": r"(?im)^\s*(?:[-*•#]+\s*)?(?:\*\*)?waste\s*category(?:\*\*)?\s*:\s*",
    "material_composition": r"(?im)^\s*(?:[-*•#]+\s*)?(?:\*\*)?material\s*composition(?:\*\*)?\s*:\s*",
    "condition_or_contamination": r"(?im)^\s*(?:[-*•#]+\s*)?(?:\*\*)?(?:condition(?:\s*(?:or|/|&)\s*contamination)?|contamination)(?:\*\*)?\s*:\s*",
    "recyclability": r"(?im)^\s*(?:[-*•#]+\s*)?(?:\*\*)?recyclability(?:\*\*)?\s*:\s*",
    "risk_level": r"(?im)^\s*(?:[-*•#]+\s*)?(?:\*\*)?risk\s*level(?:\*\*)?\s*:\s*",
    "recommended_segregation": r"(?im)^\s*(?:[-*•#]+\s*)?(?:\*\*)?(?:recommended\s*)?segregation(?:\*\*)?\s*:\s*",
    "safe_disposal_method": r"(?im)^\s*(?:[-*•#]+\s*)?(?:\*\*)?(?:safe\s*)?disposal(?:\s*method)?(?:\*\*)?\s*:\s*",
    "reuse_or_repair": r"(?im)^\s*(?:[-*•#]+\s*)?(?:\*\*)?reuse(?:\s*(?:or|/|&)\s*repair)?(?:\s*possibilities)?(?:\*\*)?\s*:\s*",
    "environmental_impact": r"(?im)^\s*(?:[-*•#]+\s*)?(?:\*\*)?environmental\s*impact(?:\*\*)?\s*:\s*",
    "safety_precautions": r"(?im)^\s*(?:[-*•#]+\s*)?(?:\*\*)?safety\s*(?:precautions|warnings?)(?:\*\*)?\s*:\s*",
    "clarifying_question": r"(?im)^\s*(?:[-*•#]+\s*)?(?:\*\*)?clarifying\s*questions?(?:\*\*)?\s*:\s*",
}


# ---------------------------------------------------------------------------
# Pure Python Core Logic (Unit-Testable Without Streamlit)
# ---------------------------------------------------------------------------

def get_default_model_config() -> Dict[str, str]:
    """Read optional verified model settings from .env. Defaults to empty strings."""
    return {
        "endpoint_url": os.getenv("WASTEWISE_ENDPOINT_URL", "").strip(),
        "model_id": os.getenv("WASTEWISE_MODEL_ID", "").strip(),
        "api_key": os.getenv("WASTEWISE_API_KEY", "").strip(),
    }


def make_config_signature(endpoint_url: str, model_id: str, api_key: str) -> Tuple[str, str, str]:
    return ((endpoint_url or "").strip(), (model_id or "").strip(), (api_key or "").strip())


def is_model_configured(endpoint_url: str, model_id: str) -> bool:
    """Return True when endpoint URL syntax and model_id are populated (NOT yet verified!)."""
    url = (endpoint_url or "").strip()
    mid = (model_id or "").strip()
    return bool(mid) and (url.startswith("http://") or url.startswith("https://"))


def is_endpoint_verified(
    endpoint_url: str,
    model_id: str,
    api_key: str,
    verified_ok: bool,
    verified_signature: Optional[Tuple[str, str, str]],
) -> bool:
    """
    Return True ONLY when:
      1. endpoint_url and model_id are validly populated, AND
      2. a live verification probe succeeded (verified_ok is True), AND
      3. none of (endpoint_url, model_id, api_key) changed since verification.
    """
    if not verified_ok or not is_model_configured(endpoint_url, model_id):
        return False
    return make_config_signature(endpoint_url, model_id, api_key) == verified_signature


def build_user_prompt(query: str, language: str) -> str:
    lang_meta = LANGUAGE_OPTIONS.get(language, LANGUAGE_OPTIONS["English"])
    return (
        f"Selected language: {language}\n"
        f"{lang_meta['instruction_suffix']}\n\n"
        f"Household waste description:\n{query.strip()}"
    )


def normalize_risk_level(raw_risk: str) -> str:
    txt = (raw_risk or "").strip().lower()
    if not txt:
        return "Unknown"
    if "high" in txt or "critical" in txt or "severe" in txt:
        return "High"
    if "medium" in txt or "moderate" in txt:
        return "Medium"
    if "low" in txt or "minimal" in txt:
        return "Low"
    return "Unknown"


def has_active_clarification(clarifying_text: str) -> bool:
    cleaned = re.sub(r"[^a-z0-9?]+", " ", (clarifying_text or "").strip().lower()).strip()
    if not cleaned:
        return False
    none_phrases = {
        "none", "none needed", "n a", "na", "no", "not needed", "not required",
        "not applicable", "no clarification needed", "no clarifying question needed",
    }
    if cleaned in none_phrases or cleaned.startswith("none needed") or cleaned.startswith("not needed"):
        return False
    return True


def parse_structured_response(raw_text: str) -> Dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        return {"fields": {k: "" for k, _ in STRUCTURED_FIELDS}, "matched_count": 0, "raw_text": ""}

    matches: List[Tuple[int, int, str]] = []
    for key, pattern in FIELD_PATTERNS.items():
        m = re.search(pattern, text)
        if m:
            matches.append((m.start(), m.end(), key))

    matches.sort(key=lambda item: item[0])
    parsed: Dict[str, str] = {k: "" for k, _ in STRUCTURED_FIELDS}

    for idx, (_, val_start, key) in enumerate(matches):
        val_end = matches[idx + 1][0] if idx + 1 < len(matches) else len(text)
        value = text[val_start:val_end].strip()
        value = re.sub(r"^\*\*\s*", "", value)
        value = re.sub(r"\s*\*\*$", "", value)
        parsed[key] = value.strip()

    matched_count = sum(1 for v in parsed.values() if v)
    return {
        "fields": parsed,
        "matched_count": matched_count,
        "risk_normalized": normalize_risk_level(parsed.get("risk_level", "")),
        "needs_clarification": has_active_clarification(parsed.get("clarifying_question", "")),
        "raw_text": text,
    }


def _send_chat_request(
    endpoint_url: str,
    model_id: str,
    messages: List[Dict[str, str]],
    api_key: str = "",
    temperature: float = 0.2,
    max_tokens: int = 900,
    timeout_sec: int = 60,
) -> Tuple[str, float]:
    if not is_model_configured(endpoint_url, model_id):
        raise RuntimeError(
            "Model endpoint is not configured. Provide a verified HTTP(S) inference URL "
            "and trained model ID first."
        )

    url = endpoint_url.strip()
    payload = {
        "model": model_id.strip(),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw_body = resp.read().decode("utf-8")
            status_code = getattr(resp, "status", 200)
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace")[:350]
        except Exception:
            pass
        raise RuntimeError(
            f"Endpoint returned HTTP {e.code} ({e.reason}). "
            f"Check your endpoint URL, model ID, and API key. Details: {err_body}"
        ) from e
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Could not reach endpoint ({e.reason}). Confirm the server/deployment is running."
        ) from e
    except http.client.HTTPException as e:
        raise RuntimeError(
            f"Connection to endpoint was interrupted ({e}). Verify the server is healthy."
        ) from e
    except TimeoutError as e:
        raise RuntimeError(f"Request timed out after {timeout_sec}s.") from e

    latency_sec = round(time.perf_counter() - t0, 2)

    try:
        data = json.loads(raw_body)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Endpoint returned non-JSON response (HTTP {status_code}).") from e

    content = ""
    if isinstance(data, dict):
        choices = data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message")
            if isinstance(msg, dict) and msg.get("content"):
                content = str(msg["content"])
            elif choices[0].get("text"):
                content = str(choices[0]["text"])
        elif data.get("generated_text"):
            content = str(data["generated_text"])
        elif data.get("response"):
            content = str(data["response"])
    elif isinstance(data, list) and data and isinstance(data[0], dict) and data[0].get("generated_text"):
        content = str(data[0]["generated_text"])

    if not content.strip():
        raise RuntimeError("Endpoint responded with HTTP 200, but returned no generated text.")
    return content, latency_sec


def verify_model_endpoint(
    endpoint_url: str,
    model_id: str,
    api_key: str = "",
    timeout_sec: int = 25,
) -> Tuple[bool, str, float]:
    """
    Live end-to-end verification probe. Returns (True, message, latency) ONLY if
    the endpoint accepts credentials, serves the exact model_id, and returns text.
    """
    try:
        content, latency = _send_chat_request(
            endpoint_url=endpoint_url,
            model_id=model_id,
            messages=[{"role": "user", "content": "Reply with OK."}],
            api_key=api_key,
            temperature=0.0,
            max_tokens=12,
            timeout_sec=timeout_sec,
        )
        preview = content.strip().replace("\n", " ")[:50]
        return True, f"Verified live response in {latency}s (model reply: '{preview}')", latency
    except RuntimeError as exc:
        return False, str(exc), 0.0


def query_openai_compatible_model(
    endpoint_url: str,
    model_id: str,
    user_query: str,
    language: str,
    api_key: str = "",
    temperature: float = 0.2,
    max_tokens: int = 900,
    timeout_sec: int = 60,
) -> Dict[str, Any]:
    content, latency_sec = _send_chat_request(
        endpoint_url=endpoint_url,
        model_id=model_id,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(user_query, language)},
        ],
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_sec=timeout_sec,
    )
    parsed = parse_structured_response(content)
    parsed["latency_sec"] = latency_sec
    parsed["model_id"] = model_id.strip()
    parsed["endpoint_url"] = endpoint_url.strip()
    return parsed


def load_real_evaluation_summary(results_dir: Path = Path("results")) -> Optional[Dict[str, Any]]:
    """Load real evaluation comparison metrics ONLY if present on disk."""
    summary_path = results_dir / "comparison_summary.json"
    if not summary_path.exists():
        return None
    try:
        with summary_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def safe_html(text: str, fallback: str = "Not specified by model") -> str:
    val = (text or "").strip()
    if not val:
        val = fallback
    return html.escape(val).replace("\n", "<br>")


# ---------------------------------------------------------------------------
# Streamlit UI (Green-and-White Responsive Eco Theme)
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
:root {
    --ww-bg: #FFFFFF;
    --ww-surface: #F4F9F5;
    --ww-surface-strong: #E8F4EC;
    --ww-primary: #1B6B46;
    --ww-primary-hover: #145336;
    --ww-border: #D4E6DB;
    --ww-text: #15261D;
    --ww-muted: #4E6659;
    --ww-low-bg: #E7F6EC;
    --ww-low-fg: #145A32;
    --ww-med-bg: #FFF6E0;
    --ww-med-fg: #9A6700;
    --ww-high-bg: #FDECEC;
    --ww-high-fg: #B42318;
    --ww-radius: 12px;
}

.stApp { background-color: var(--ww-bg); color: var(--ww-text); }
.block-container { max-width: 980px; padding-top: 1.5rem; padding-bottom: 3rem; }

.ww-hero {
    background: linear-gradient(135deg, #F2FAF5 0%, #FFFFFF 65%, #EAF6EE 100%);
    border: 1px solid var(--ww-border);
    border-left: 5px solid var(--ww-primary);
    border-radius: var(--ww-radius);
    padding: 1.35rem 1.5rem;
    margin-bottom: 1.25rem;
}
.ww-hero-top {
    display: flex; flex-wrap: wrap; align-items: center;
    justify-content: space-between; gap: 0.75rem; margin-bottom: 0.45rem;
}
.ww-brand {
    font-size: 1.75rem; font-weight: 800; color: var(--ww-primary);
    letter-spacing: -0.02em; margin: 0; line-height: 1.2;
}
.ww-subtitle { font-size: 0.98rem; color: var(--ww-muted); margin: 0; line-height: 1.45; }

.ww-pill {
    display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.82rem;
    font-weight: 600; padding: 0.32rem 0.78rem; border-radius: 999px;
    border: 1px solid transparent; white-space: nowrap;
}
.ww-pill-connected { background-color: var(--ww-low-bg); color: var(--ww-low-fg); border-color: #B7E4C7; }
.ww-pill-unverified { background-color: #EFF6FF; color: #1D4ED8; border-color: #BFDBFE; }
.ww-pill-unavailable { background-color: var(--ww-med-bg); color: var(--ww-med-fg); border-color: #F5D08A; }

.ww-notice-unavailable {
    background-color: #FFFBF0; border: 1px solid #F3D19C; border-left: 5px solid #D97706;
    border-radius: var(--ww-radius); padding: 1.15rem 1.3rem; margin: 1rem 0; color: #5C3D00;
}
.ww-notice-unavailable h4 { margin: 0 0 0.4rem 0; font-size: 1.05rem; color: #8A5300; }
.ww-notice-unavailable p { margin: 0.25rem 0; font-size: 0.93rem; line-height: 1.5; }

.ww-notice-verify {
    background-color: #F0F7FF; border: 1px solid #BFDBFE; border-left: 5px solid #2563EB;
    border-radius: var(--ww-radius); padding: 1.05rem 1.25rem; margin: 1rem 0; color: #1E3A8A;
}
.ww-notice-verify h4 { margin: 0 0 0.35rem 0; font-size: 1.02rem; color: #1D4ED8; }
.ww-notice-verify p { margin: 0.2rem 0; font-size: 0.92rem; line-height: 1.5; }

.ww-grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.85rem; margin: 1rem 0; }
.ww-grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.9rem; margin: 0.9rem 0; }

.ww-card {
    background-color: var(--ww-bg); border: 1px solid var(--ww-border);
    border-radius: var(--ww-radius); padding: 1rem 1.1rem;
    box-shadow: 0 1px 2px rgba(21, 38, 29, 0.04);
}
.ww-card-soft {
    background-color: var(--ww-surface); border: 1px solid var(--ww-border);
    border-radius: var(--ww-radius); padding: 1rem 1.15rem;
}
.ww-card-label {
    font-size: 0.76rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.05em; color: var(--ww-muted); margin-bottom: 0.35rem;
}
.ww-card-value { font-size: 1.02rem; font-weight: 700; color: var(--ww-text); line-height: 1.35; }
.ww-card-body { font-size: 0.95rem; color: var(--ww-text); line-height: 1.55; }

.ww-risk-badge {
    display: inline-block; font-size: 0.9rem; font-weight: 700;
    padding: 0.25rem 0.72rem; border-radius: 999px;
}
.ww-risk-low { background-color: var(--ww-low-bg); color: var(--ww-low-fg); border: 1px solid #B7E4C7; }
.ww-risk-medium { background-color: var(--ww-med-bg); color: var(--ww-med-fg); border: 1px solid #F5D08A; }
.ww-risk-high { background-color: var(--ww-high-bg); color: var(--ww-high-fg); border: 1px solid #F5B5B2; }
.ww-risk-unknown { background-color: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; }

.ww-safety-box {
    border-radius: var(--ww-radius); padding: 1.05rem 1.2rem; margin: 0.9rem 0;
    border: 1px solid #B7E4C7; border-left: 5px solid var(--ww-primary);
    background-color: var(--ww-surface);
}
.ww-safety-high { background-color: #FEF3F2; border-color: #FECDCA; border-left-color: #D92D20; }
.ww-safety-medium { background-color: #FFFAEB; border-color: #FEDF89; border-left-color: #DC6803; }

.ww-clarify-box {
    background-color: #F0F9FF; border: 1px solid #B9E6FE; border-left: 5px solid #0284C7;
    border-radius: var(--ww-radius); padding: 1rem 1.2rem; margin: 0.9rem 0;
}

div.stButton > button[kind="primary"] {
    background-color: var(--ww-primary); color: #FFFFFF;
    border: 1px solid var(--ww-primary); border-radius: 10px;
    font-weight: 600; padding: 0.6rem 1.2rem;
}
div.stButton > button[kind="primary"]:hover {
    background-color: var(--ww-primary-hover); border-color: var(--ww-primary-hover);
}
div.stButton > button[kind="secondary"] {
    background-color: var(--ww-surface); color: var(--ww-primary);
    border: 1px solid var(--ww-border); border-radius: 999px;
    font-size: 0.85rem; font-weight: 600; padding: 0.35rem 0.75rem;
}
div.stButton > button[kind="secondary"]:hover {
    background-color: var(--ww-surface-strong); border-color: var(--ww-primary);
}

.ww-disclaimer {
    margin-top: 2rem; background-color: #F8FAF9; border: 1px solid var(--ww-border);
    border-radius: var(--ww-radius); padding: 0.95rem 1.15rem;
    font-size: 0.86rem; color: var(--ww-muted); line-height: 1.5;
}

@media (max-width: 768px) {
    .block-container { padding-left: 0.85rem; padding-right: 0.85rem; padding-top: 0.9rem; }
    .ww-brand { font-size: 1.38rem; }
    .ww-hero { padding: 1rem 1.05rem; }
    .ww-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .ww-grid-2 { grid-template-columns: 1fr; }
}
@media (max-width: 480px) {
    .ww-grid-4 { grid-template-columns: 1fr; }
}
</style>
"""


def render_risk_badge_html(risk_norm: str, raw_risk: str = "") -> str:
    css_map = {"Low": "ww-risk-low", "Medium": "ww-risk-medium", "High": "ww-risk-high"}
    cls = css_map.get(risk_norm, "ww-risk-unknown")
    label = risk_norm if risk_norm != "Unknown" else (raw_risk.strip() or "Unknown")
    return f'<span class="ww-risk-badge {cls}">{html.escape(label)}</span>'


def render_streamlit_app() -> None:
    import streamlit as st

    st.set_page_config(
        page_title=f"{APP_TITLE} — Sustainable Waste Management",
        page_icon="♻️",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # 1. Initialize session state cleanly
    defaults = get_default_model_config()
    st.session_state.setdefault("waste_query", "")
    st.session_state.setdefault("selected_language", "English")
    st.session_state.setdefault("endpoint_url", defaults["endpoint_url"])
    st.session_state.setdefault("model_id", defaults["model_id"])
    st.session_state.setdefault("api_key", defaults["api_key"])
    st.session_state.setdefault("verified_ok", False)
    st.session_state.setdefault("verified_signature", None)
    st.session_state.setdefault("verification_msg", "")
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("last_error", None)
    st.session_state.setdefault("show_unavailable_notice", False)

    # 2. Safe Streamlit callbacks (run BEFORE widgets render — fixes StreamlitAPIException!)
    def _clear_inputs_callback() -> None:
        st.session_state["waste_query"] = ""
        st.session_state["last_result"] = None
        st.session_state["last_error"] = None
        st.session_state["show_unavailable_notice"] = False

    def _load_example_callback(example_text: str) -> None:
        st.session_state["waste_query"] = example_text
        st.session_state["last_error"] = None
        st.session_state["show_unavailable_notice"] = False

    def _invalidate_verification_callback() -> None:
        st.session_state["verified_ok"] = False
        st.session_state["verified_signature"] = None
        st.session_state["verification_msg"] = ""
        st.session_state["last_result"] = None
        st.session_state["last_error"] = None

    # 3. Sidebar: Verified Model Connection & Live Probe
    with st.sidebar:
        st.markdown("### Model Connection")
        st.caption(
            "Enter your verified inference endpoint and AutoScientist fine-tuned model ID, "
            "then click **Verify Endpoint**. The app marks the model as connected ONLY after "
            "a live test response succeeds."
        )
        st.text_input(
            "Verified Inference Endpoint URL",
            key="endpoint_url",
            placeholder="https://<verified-endpoint>/v1/chat/completions",
            on_change=_invalidate_verification_callback,
        )
        st.text_input(
            "Fine-Tuned Model ID",
            key="model_id",
            placeholder="e.g., your-username/wastewise-qwen3.5-2b-sft",
            on_change=_invalidate_verification_callback,
        )
        st.text_input(
            "API Key / Bearer Token (if required)",
            key="api_key",
            type="password",
            on_change=_invalidate_verification_callback,
        )

        configured_now = is_model_configured(
            st.session_state["endpoint_url"], st.session_state["model_id"]
        )
        if st.button(
            "Verify Model Endpoint",
            type="primary",
            use_container_width=True,
            disabled=not configured_now,
        ):
            with st.spinner("Probing model endpoint..."):
                ok, msg, _ = verify_model_endpoint(
                    endpoint_url=st.session_state["endpoint_url"],
                    model_id=st.session_state["model_id"],
                    api_key=st.session_state["api_key"],
                )
            st.session_state["verified_ok"] = ok
            st.session_state["verified_signature"] = (
                make_config_signature(
                    st.session_state["endpoint_url"],
                    st.session_state["model_id"],
                    st.session_state["api_key"],
                )
                if ok
                else None
            )
            st.session_state["verification_msg"] = msg
            st.session_state["show_unavailable_notice"] = False

        verified_now = is_endpoint_verified(
            st.session_state["endpoint_url"],
            st.session_state["model_id"],
            st.session_state["api_key"],
            st.session_state["verified_ok"],
            st.session_state["verified_signature"],
        )
        if verified_now:
            st.success(st.session_state["verification_msg"] or "Endpoint verified.")
        elif st.session_state["verification_msg"]:
            st.error(f"Verification failed: {st.session_state['verification_msg']}")
        elif configured_now:
            st.info("Endpoint settings entered. Click **Verify Model Endpoint** to confirm live access.")

        st.markdown("---")
        st.markdown("### Evaluation Results")
        eval_summary = load_real_evaluation_summary()
        if eval_summary:
            st.success("Loaded real comparison results (`results/comparison_summary.json`).")
            ov = eval_summary.get("overall_comparison", [])
            if ov:
                key_subset = {
                    "waste_classification_accuracy": "Category Acc",
                    "macro_f1": "Macro F1",
                    "risk_classification_accuracy": "Risk Acc",
                    "structured_full_12_compliance_rate": "12-Field Comp",
                }
                for row in ov:
                    if row.get("metric_key") in key_subset:
                        st.metric(
                            label=key_subset[row["metric_key"]],
                            value=f"{row['finetuned']:.1f}%",
                            delta=row.get("delta_formatted", ""),
                        )
            with st.expander("Full Evaluation JSON"):
                st.json(eval_summary)
        else:
            st.info(
                "No real evaluation summary found yet (`results/comparison_summary.json`). "
                "Run `scripts/evaluate_model.py` and `scripts/compare_results.py` to populate."
            )

    configured = is_model_configured(
        st.session_state["endpoint_url"], st.session_state["model_id"]
    )
    verified = is_endpoint_verified(
        st.session_state["endpoint_url"],
        st.session_state["model_id"],
        st.session_state["api_key"],
        st.session_state["verified_ok"],
        st.session_state["verified_signature"],
    )

    # 4. Hero Header — "Model Connected" ONLY when verified == True
    if verified:
        pill_html = (
            f'<span class="ww-pill ww-pill-connected">'
            f'● Model Connected (Verified): {html.escape(st.session_state["model_id"])}</span>'
        )
    elif configured:
        pill_html = (
            '<span class="ww-pill ww-pill-unverified">'
            '● Endpoint Configured — Verification Required</span>'
        )
    else:
        pill_html = (
            '<span class="ww-pill ww-pill-unavailable">'
            '● AutoScientist Model: Training / Unavailable</span>'
        )

    st.markdown(
        f"""
        <div class="ww-hero">
            <div class="ww-hero-top">
                <h1 class="ww-brand">♻️ {APP_TITLE}</h1>
                {pill_html}
            </div>
            <p class="ww-subtitle">{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Status Notice Banner
    if not configured:
        st.markdown(
            """
            <div class="ww-notice-unavailable">
                <h4>AutoScientist Fine-Tuned Model Currently Training / Unavailable</h4>
                <p>
                    WasteWise AI uses <strong>only your actual AutoScientist fine-tuned model</strong>
                    (base: <code>Qwen/Qwen3.5-2B</code>) for predictions—no fake or hardcoded answers are generated.
                </p>
                <p>
                    Once training finishes and your model is served, open the <strong>Model Connection</strong>
                    sidebar, enter the verified endpoint URL and model ID, and click <strong>Verify Model Endpoint</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif not verified:
        st.markdown(
            """
            <div class="ww-notice-verify">
                <h4>Endpoint Configured — Live Verification Required</h4>
                <p>
                    An endpoint URL and model ID are present, but live connectivity has not been verified yet.
                    Open the <strong>Model Connection</strong> sidebar and click <strong>Verify Model Endpoint</strong>
                    (or click below) before running live predictions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Verify Model Endpoint Now", type="primary"):
            with st.spinner("Verifying live endpoint..."):
                ok, msg, _ = verify_model_endpoint(
                    endpoint_url=st.session_state["endpoint_url"],
                    model_id=st.session_state["model_id"],
                    api_key=st.session_state["api_key"],
                )
            st.session_state["verified_ok"] = ok
            st.session_state["verified_signature"] = (
                make_config_signature(
                    st.session_state["endpoint_url"],
                    st.session_state["model_id"],
                    st.session_state["api_key"],
                )
                if ok
                else None
            )
            st.session_state["verification_msg"] = msg
            st.rerun()

    # 5. Language Selector
    lang_col, info_col = st.columns([1.2, 2.3], vertical_alignment="bottom")
    with lang_col:
        selected_lang = st.selectbox(
            "Response Language",
            options=list(LANGUAGE_OPTIONS.keys()),
            format_func=lambda k: LANGUAGE_OPTIONS[k]["label"],
            key="selected_language",
        )
    with info_col:
        st.caption(
            "Include item type, material, physical condition (clean, oily, broken, swollen, expired), "
            "and any contamination for accurate risk and segregation guidance."
        )

    # 6. Example Query Chips (uses safe on_click callbacks)
    st.markdown("**Quick Example Queries** *(click to load into the input box)*")
    examples = EXAMPLE_QUERIES[selected_lang]
    all_cols = st.columns(3) + st.columns(3)
    for idx, ex in enumerate(examples):
        with all_cols[idx]:
            st.button(
                ex["tag"],
                key=f"ex_{selected_lang}_{idx}",
                use_container_width=True,
                on_click=_load_example_callback,
                args=(ex["query"],),
            )

    # 7. Waste Description Input + Action Buttons (Clear uses safe on_click callback!)
    user_query = st.text_area(
        "Describe household waste items and their condition",
        key="waste_query",
        height=115,
        placeholder=LANGUAGE_OPTIONS[selected_lang]["placeholder"],
    )

    action_col, clear_col = st.columns([3.5, 1])
    with action_col:
        analyze_clicked = st.button("Analyze Waste", type="primary", use_container_width=True)
    with clear_col:
        st.button("Clear", use_container_width=True, on_click=_clear_inputs_callback)

    # 8. Handle Analyze Click (strictly requires verified live endpoint)
    if analyze_clicked:
        st.session_state["last_error"] = None
        if not user_query.strip():
            st.warning("Please enter a description of the waste item and its condition first.")
        elif not verified:
            st.session_state["last_result"] = None
            st.session_state["show_unavailable_notice"] = True
        else:
            st.session_state["show_unavailable_notice"] = False
            with st.spinner(f"Running live inference on {st.session_state['model_id']}..."):
                try:
                    result = query_openai_compatible_model(
                        endpoint_url=st.session_state["endpoint_url"],
                        model_id=st.session_state["model_id"],
                        user_query=user_query,
                        language=selected_lang,
                        api_key=st.session_state["api_key"],
                    )
                    st.session_state["last_result"] = result
                except RuntimeError as exc:
                    st.session_state["verified_ok"] = False
                    st.session_state["verified_signature"] = None
                    st.session_state["verification_msg"] = str(exc)
                    st.session_state["last_result"] = None
                    st.session_state["last_error"] = str(exc)

    if st.session_state["show_unavailable_notice"] and not verified:
        if configured:
            st.warning(
                "Endpoint Verification Required: Click **Verify Model Endpoint** first to confirm "
                "your trained model is reachable before running live analysis."
            )
        else:
            st.error(
                "Model Unavailable: Your AutoScientist fine-tuned WasteWise AI model is still training "
                "or not yet connected. No simulated or hardcoded prediction was generated."
            )

    if st.session_state["last_error"]:
        st.error(f"Live Model Inference Error: {st.session_state['last_error']}")

    # 9. Render Structured Live Prediction Output
    result = st.session_state.get("last_result")
    if result:
        fields = result["fields"]
        risk_norm = result["risk_normalized"]
        needs_clar = result["needs_clarification"]

        st.markdown("### Live WasteWise AI Analysis")
        st.caption(
            f"Verified Model: `{result['model_id']}` · Latency: `{result['latency_sec']}s` · "
            f"Structured fields parsed: `{result['matched_count']}/12`"
        )

        if needs_clar:
            st.markdown(
                f"""
                <div class="ww-clarify-box">
                    <div class="ww-card-label" style="color:#0369A1;">Clarifying Question Needed</div>
                    <div class="ww-card-body">{safe_html(fields.get("clarifying_question", ""))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div class="ww-grid-4">
                <div class="ww-card">
                    <div class="ww-card-label">Waste Classification</div>
                    <div class="ww-card-value">{safe_html(fields.get("waste_category", ""))}</div>
                </div>
                <div class="ww-card">
                    <div class="ww-card-label">Material Identification</div>
                    <div class="ww-card-value">{safe_html(fields.get("material_composition", ""))}</div>
                </div>
                <div class="ww-card">
                    <div class="ww-card-label">Recyclability Status</div>
                    <div class="ww-card-value">{safe_html(fields.get("recyclability", ""))}</div>
                </div>
                <div class="ww-card">
                    <div class="ww-card-label">Risk Level</div>
                    <div class="ww-card-value">{render_risk_badge_html(risk_norm, fields.get("risk_level", ""))}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="ww-grid-2">
                <div class="ww-card-soft">
                    <div class="ww-card-label">Identified Waste Item</div>
                    <div class="ww-card-body">{safe_html(fields.get("waste_item", ""))}</div>
                </div>
                <div class="ww-card-soft">
                    <div class="ww-card-label">Condition &amp; Contamination</div>
                    <div class="ww-card-body">{safe_html(fields.get("condition_or_contamination", ""))}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="ww-grid-2">
                <div class="ww-card">
                    <div class="ww-card-label">Recommended Waste Segregation</div>
                    <div class="ww-card-body">{safe_html(fields.get("recommended_segregation", ""))}</div>
                </div>
                <div class="ww-card">
                    <div class="ww-card-label">Safe Disposal Instructions</div>
                    <div class="ww-card-body">{safe_html(fields.get("safe_disposal_method", ""))}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="ww-grid-2">
                <div class="ww-card">
                    <div class="ww-card-label">Reuse, Repair &amp; Recycling Suggestions</div>
                    <div class="ww-card-body">{safe_html(fields.get("reuse_or_repair", ""))}</div>
                </div>
                <div class="ww-card">
                    <div class="ww-card-label">Environmental Impact</div>
                    <div class="ww-card-body">{safe_html(fields.get("environmental_impact", ""))}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        safety_cls = "ww-safety-box"
        safety_title = "Safety Precautions"
        if risk_norm == "High":
            safety_cls += " ww-safety-high"
            safety_title = "⚠️ High-Risk Hazardous Waste Safety Precautions"
        elif risk_norm == "Medium":
            safety_cls += " ww-safety-medium"
            safety_title = "⚠️ Safety Precautions (Medium Risk)"

        st.markdown(
            f"""
            <div class="{safety_cls}">
                <div class="ww-card-label">{safety_title}</div>
                <div class="ww-card-body">{safe_html(fields.get("safety_precautions", ""))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("View Raw Trained Model Output"):
            st.code(result["raw_text"], language="markdown")

    # 10. Mandatory Local-Regulation Disclaimer
    st.markdown(
        """
        <div class="ww-disclaimer">
            <strong>Local Regulation &amp; Safety Disclaimer:</strong>
            Waste segregation streams, bin color conventions, recycling acceptance, and hazardous or e-waste
            drop-off procedures vary by municipality, state pollution control board, and local regulations.
            WasteWise AI does not replace official municipal instructions or emergency hazardous-spill services.
            Always verify disposal rules with your local urban local body (ULB), gram panchayat, or authorized
            e-waste and hazardous waste collection service.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    render_streamlit_app()
