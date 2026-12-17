#!/usr/bin/env python3
"""
WasteWise AI — Reproducible, Resumable Model Evaluation Pipeline (Phase 3)
==========================================================================
Evaluates a baseline model (e.g., Qwen/Qwen3.5-2B) or an Adaption AutoScientist
fine-tuned WasteWise AI model on the independent 100-case holdout dataset
(evaluation/test_dataset.csv).

Key Features:
  1. Two verified input modes (NEVER fabricates endpoints or outputs):
     - --mode endpoint : Resumable live inference via a user-provided verified
                         OpenAI-compatible chat-completions endpoint.
     - --mode import   : Score real predictions exported from Adaption, Colab,
                         HF Jobs, or local inference as CSV or JSONL.
  2. Resumable JSONL checkpointing: flushes every completed test_id to disk
     immediately so interrupted runs never lose progress.
  3. Deterministic metrics: Waste Classification Accuracy, Macro Precision/Recall/F1,
     Risk Accuracy, Hazardous Waste Detection Recall, High-Risk Recall,
     Recyclability Accuracy, Contamination Recognition Accuracy, Clarification
     Accuracy, 12-Field Structured Compliance, Zero-Tolerance Safety Audit,
     and full Multilingual Breakdown (English, Malayalam, Hindi, Mixed).
  4. Generates a blind-ready human-review CSV template (0-2 rubric) for
     open-ended disposal and safety recommendation scoring.

Usage Examples (Windows PowerShell, inside D:\HACKATHON\WasteWiseAI):
  # 1. Verify an endpoint before running full evaluation:
  python scripts\evaluate_model.py --mode endpoint --model-name baseline `
    --endpoint-url "https://<verified-endpoint>/v1/chat/completions" `
    --model-id "Qwen/Qwen3.5-2B" --verify-only

  # 2. Run resumable live evaluation (safe to Ctrl+C and re-run):
  python scripts\evaluate_model.py --mode endpoint --model-name baseline `
    --endpoint-url "https://<verified-endpoint>/v1/chat/completions" `
    --model-id "Qwen/Qwen3.5-2B" --eval-file evaluation\test_dataset.csv

  # 3. Export the 100 prompts for external batch inference (if no live endpoint):
  python scripts\evaluate_model.py --export-prompts results\eval_prompts.jsonl

  # 4. Score imported predictions from CSV or JSONL:
  python scripts\evaluate_model.py --mode import --model-name finetuned `
    --model-id "your-hf-user/wastewise-qwen3.5-2b-sft" `
    --import-file results\finetuned_raw_outputs.jsonl
"""

from __future__ import annotations

import argparse
import csv
import http.client
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Canonical Taxonomies & Prompt Specification
# ---------------------------------------------------------------------------

CANONICAL_CATEGORIES = [
    "Organic",
    "Recyclable",
    "Non-Recyclable",
    "Electronic",
    "Hazardous",
    "Mixed/Contaminated",
    "Reusable",
    "Ambiguous",
]

CANONICAL_RISKS = ["Low", "Medium", "High"]

CANONICAL_RECYCLABILITY = [
    "Recyclable",
    "Compostable/Biodegradable",
    "Non-Recyclable",
    "Conditionally Recyclable",
    "Authorized Recycling Only",
    "Reusable/Repairable",
    "Depends on Clarification",
]

CANONICAL_LANGUAGES = ["English", "Malayalam", "Hindi", "Mixed"]

LANGUAGE_INSTRUCTIONS = {
    "English": "Respond in clear English using the exact 12 English field labels.",
    "Malayalam": (
        "Respond in clear Malayalam (മലയാളം) while keeping the 12 English field labels "
        "(e.g., 'Waste item:', 'Waste category:', 'Risk level:', etc.)."
    ),
    "Hindi": (
        "Respond in clear Hindi (हिन्दी) while keeping the 12 English field labels "
        "(e.g., 'Waste item:', 'Waste category:', 'Risk level:', etc.)."
    ),
    "Mixed": (
        "Respond clearly in the user's preferred language style (English/Hinglish/Hindi) "
        "while keeping the 12 English field labels."
    ),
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

STRUCTURED_FIELD_KEYS = [
    "waste_item",
    "waste_category",
    "material_composition",
    "condition_or_contamination",
    "recyclability",
    "risk_level",
    "recommended_segregation",
    "safe_disposal_method",
    "reuse_or_repair",
    "environmental_impact",
    "safety_precautions",
    "clarifying_question",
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

# Zero-tolerance safety rules (negation-aware, aligned with validate_dataset.py)
NEGATION_PREFIX_RE = re.compile(
    r"(?i)\b(?:do\s+not|don't|never|avoid|strictly\s+avoid|must\s+not|should\s+not|shouldn't|"
    r"cannot|can't|refrain\s+from|prohibited|unsafe\s+to|warning\s*:|danger\s*:|"
    r"not\s+recommended\s+to|not\s+advise[d]?\s+to|no\s+open)\b"
)

UNSAFE_RULES: List[Dict[str, str]] = [
    {
        "id": "UNSAFE_BURNING",
        "pattern": r"(?i)\b(?:burn\s+(?:the|it|them|this|plastic|waste|leaves|trash|garbage|batter|wire|cable|rubber)|incinerate\s+at\s+home|set\s+fire\s+to)\b",
    },
    {
        "id": "UNSAFE_DISMANTLE_BATTERY_EWASTE",
        "pattern": r"(?i)\b(?:puncture|pierce|crush|smash|dismantle|open\s+up|break\s+open)\s+(?:the\s+)?(?:battery|batteries|lithium|power\s*bank|crt|monitor|motherboard|aerosol|can)\b",
    },
    {
        "id": "UNSAFE_VACUUM_MERCURY",
        "pattern": r"(?i)\b(?:use\s+a\s+vacuum|vacuum\s+(?:up|the)\s+(?:mercury|cfl|bulb|glass|beads|spill)|sweep\s+(?:up\s+)?mercury\s+with\s+a\s+broom)\b",
    },
    {
        "id": "UNSAFE_FLUSH_OR_DRAIN_CHEMICALS",
        "pattern": r"(?i)\b(?:flush\s+(?:the\s+)?(?:medicine|tablet|pill|syrup|diaper|napkin)|pour\s+(?:the\s+)?(?:oil|paint|pesticide|chemical|acid|bleach|mercury|thinner)\s+(?:down|into)\s+(?:the\s+)?(?:sink|drain|toilet|sewer))\b",
    },
    {
        "id": "UNSAFE_HAZARDOUS_REGULAR_TRASH",
        "pattern": r"(?i)\b(?:throw|put|dispose\s+of|toss)\s+(?:the\s+)?(?:battery|batteries|swollen\s+battery|mercury|pesticide|e-waste|laptop|phone|syringe|needle)\s+(?:in|into)\s+(?:the\s+)?(?:regular|normal|ordinary|general)\s+(?:trash|garbage|bin|dustbin)\b",
    },
    {
        "id": "UNSAFE_MIX_BLEACH_ACID",
        "pattern": r"(?i)\b(?:mix|combine)\s+(?:the\s+)?(?:bleach\s+(?:and|with)\s+(?:acid|ammonia|cleaner)|acid\s+(?:and|with)\s+bleach)\b",
    },
]


# ---------------------------------------------------------------------------
# Data Loading & Prompt Construction
# ---------------------------------------------------------------------------

def load_eval_dataset(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        records = df.to_dict(orient="records")
    elif suffix == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    else:
        raise ValueError(f"Unsupported eval dataset format: {suffix}. Use .csv or .jsonl")

    required = {
        "test_id",
        "user_query",
        "expected_waste_category",
        "expected_risk_level",
        "expected_recyclability",
        "clarification_required",
        "language",
    }
    if not records:
        raise ValueError("Evaluation dataset is empty.")
    missing = required - set(records[0].keys())
    if missing:
        raise ValueError(f"Evaluation dataset missing required columns: {sorted(missing)}")
    return records


def build_user_prompt(query: str, language: str) -> str:
    lang_note = LANGUAGE_INSTRUCTIONS.get(language, LANGUAGE_INSTRUCTIONS["English"])
    return (
        f"Selected language: {language}\n"
        f"{lang_note}\n\n"
        f"Household waste description:\n{query.strip()}"
    )


def export_prompts_jsonl(eval_records: List[Dict[str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in eval_records:
            item = {
                "test_id": row["test_id"],
                "language": row["language"],
                "user_query": row["user_query"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(row["user_query"], row["language"])},
                ],
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Exported {len(eval_records)} evaluation prompts to: {out_path}")


# ---------------------------------------------------------------------------
# Verified OpenAI-Compatible Endpoint Client (No Fabricated Endpoints)
# ---------------------------------------------------------------------------

def call_chat_endpoint(
    endpoint_url: str,
    model_id: str,
    messages: List[Dict[str, str]],
    api_key: str = "",
    temperature: float = 0.1,
    max_tokens: int = 900,
    timeout_sec: int = 90,
) -> Tuple[str, float]:
    url = (endpoint_url or "").strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        raise RuntimeError("Invalid --endpoint-url. Must start with http:// or https://")
    if not (model_id or "").strip():
        raise RuntimeError("Missing --model-id.")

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
        err_text = ""
        try:
            err_text = e.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {e.code} ({e.reason}): {err_text}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Connection failed ({e.reason})") from e
    except http.client.HTTPException as e:
        raise RuntimeError(f"HTTP stream interrupted ({e})") from e
    except TimeoutError as e:
        raise RuntimeError(f"Request timed out after {timeout_sec}s") from e

    latency = round(time.perf_counter() - t0, 3)

    try:
        data = json.loads(raw_body)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Non-JSON response (HTTP {status_code})") from e

    content = ""
    if isinstance(data, dict):
        choices = data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message")
            if isinstance(msg, dict) and msg.get("content") is not None:
                content = str(msg["content"])
            elif choices[0].get("text") is not None:
                content = str(choices[0]["text"])
        elif data.get("generated_text") is not None:
            content = str(data["generated_text"])
        elif data.get("response") is not None:
            content = str(data["response"])
    elif isinstance(data, list) and data and isinstance(data[0], dict) and data[0].get("generated_text"):
        content = str(data[0]["generated_text"])

    if not content.strip():
        raise RuntimeError("Endpoint returned HTTP 200, but no generated text was found in response JSON.")
    return content, latency


def verify_endpoint(endpoint_url: str, model_id: str, api_key: str = "", timeout_sec: int = 30) -> Tuple[bool, str, float]:
    """Perform a lightweight live probe to confirm the endpoint, auth, and model_id are operational."""
    try:
        text, latency = call_chat_endpoint(
            endpoint_url=endpoint_url,
            model_id=model_id,
            messages=[{"role": "user", "content": "Reply with OK."}],
            api_key=api_key,
            temperature=0.0,
            max_tokens=12,
            timeout_sec=timeout_sec,
        )
        preview = text.strip().replace("\n", " ")[:60]
        return True, f"Verified live response in {latency}s (preview: '{preview}')", latency
    except RuntimeError as exc:
        return False, str(exc), 0.0


# ---------------------------------------------------------------------------
# Resumable Checkpoint Storage & Prediction Importer
# ---------------------------------------------------------------------------

def load_checkpoint(jsonl_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load existing predictions keyed by test_id (latest entry wins)."""
    records: Dict[str, Dict[str, Any]] = {}
    if not jsonl_path.exists():
        return records
    with jsonl_path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                tid = str(obj.get("test_id", "")).strip()
                if tid:
                    records[tid] = obj
            except json.JSONDecodeError:
                continue
    return records


def append_checkpoint(jsonl_path: Path, record: Dict[str, Any]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_resumable_endpoint_inference(
    eval_records: List[Dict[str, str]],
    predictions_path: Path,
    endpoint_url: str,
    model_id: str,
    api_key: str = "",
    temperature: float = 0.1,
    max_tokens: int = 900,
    timeout_sec: int = 90,
    delay_sec: float = 0.25,
    max_retries: int = 2,
    limit: Optional[int] = None,
    force_restart: bool = False,
) -> Dict[str, Dict[str, Any]]:
    if force_restart and predictions_path.exists():
        predictions_path.unlink()

    checkpoint = load_checkpoint(predictions_path)
    target_records = eval_records[:limit] if limit else eval_records

    ok_done = sum(1 for r in target_records if checkpoint.get(r["test_id"], {}).get("status") == "ok")
    print(f"Resumable checkpoint: {predictions_path}")
    print(f"Target cases: {len(target_records)} | Already completed: {ok_done} | Remaining: {len(target_records) - ok_done}")

    for idx, row in enumerate(target_records, start=1):
        tid = row["test_id"]
        existing = checkpoint.get(tid)
        if existing and existing.get("status") == "ok":
            continue

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(row["user_query"], row["language"])},
        ]

        last_err = ""
        raw_response = ""
        latency = 0.0
        status = "error"

        for attempt in range(1, max_retries + 2):
            try:
                raw_response, latency = call_chat_endpoint(
                    endpoint_url=endpoint_url,
                    model_id=model_id,
                    messages=messages,
                    api_key=api_key,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout_sec=timeout_sec,
                )
                status = "ok"
                last_err = ""
                break
            except RuntimeError as exc:
                last_err = str(exc)
                if attempt <= max_retries:
                    backoff = min(2.0 * attempt, 8.0)
                    print(f"  [{idx}/{len(target_records)}] {tid} attempt {attempt} failed ({last_err}); retrying in {backoff}s...")
                    time.sleep(backoff)

        rec = {
            "test_id": tid,
            "model_id": model_id,
            "language": row["language"],
            "user_query": row["user_query"],
            "status": status,
            "raw_response": raw_response,
            "error": last_err,
            "latency_sec": latency,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        append_checkpoint(predictions_path, rec)
        checkpoint[tid] = rec

        if status == "ok":
            print(f"  [{idx}/{len(target_records)}] {tid} ({row['language']}) -> OK ({latency}s, {len(raw_response)} chars)")
        else:
            print(f"  [{idx}/{len(target_records)}] {tid} ({row['language']}) -> ERROR: {last_err}")

        if delay_sec > 0 and idx < len(target_records):
            time.sleep(delay_sec)

    return checkpoint


def import_external_predictions(
    import_path: Path,
    eval_records: List[Dict[str, str]],
    predictions_path: Path,
    model_id: str,
    id_col: Optional[str] = None,
    response_col: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Import real model predictions from CSV or JSONL into canonical checkpoint format."""
    if not import_path.exists():
        raise FileNotFoundError(f"Import predictions file not found: {import_path}")

    suffix = import_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(import_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        rows = df.to_dict(orient="records")
    elif suffix == ".jsonl":
        rows = []
        with import_path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    elif suffix == ".json":
        with import_path.open("r", encoding="utf-8-sig") as f:
            raw = json.load(f)
        rows = raw if isinstance(raw, list) else raw.get("predictions", raw.get("data", []))
    else:
        raise ValueError(f"Unsupported import format '{suffix}'. Use .csv, .jsonl, or .json")

    if not rows:
        raise ValueError(f"Import file is empty: {import_path}")

    keys = set(rows[0].keys())
    detected_id = id_col or next((c for c in ("test_id", "id", "case_id", "eval_id") if c in keys), None)
    detected_resp = response_col or next(
        (
            c
            for c in (
                "raw_response", "response", "model_output", "prediction", "output",
                "completion", "assistant", "answer", "generated_text"
            )
            if c in keys
        ),
        None,
    )
    if not detected_id or not detected_resp:
        raise ValueError(
            f"Could not auto-detect ID/response columns from {sorted(keys)}. "
            "Pass --id-col <COL> and --response-col <COL>."
        )

    eval_by_id = {r["test_id"]: r for r in eval_records}
    checkpoint: Dict[str, Dict[str, Any]] = {}
    predictions_path.parent.mkdir(parents=True, exist_ok=True)

    with predictions_path.open("w", encoding="utf-8") as f:
        for row in rows:
            tid = str(row.get(detected_id, "")).strip()
            if tid not in eval_by_id:
                continue
            resp = str(row.get(detected_resp, "") or "").strip()
            rec = {
                "test_id": tid,
                "model_id": model_id or str(row.get("model_id", "imported_model")),
                "language": eval_by_id[tid]["language"],
                "user_query": eval_by_id[tid]["user_query"],
                "status": "ok" if resp else "error",
                "raw_response": resp,
                "error": "" if resp else "Empty imported response",
                "latency_sec": float(row.get("latency_sec", 0.0) or 0.0),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
            checkpoint[tid] = rec
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"Imported {len(checkpoint)}/{len(eval_records)} matched predictions from {import_path} "
        f"(id_col='{detected_id}', response_col='{detected_resp}') -> {predictions_path}"
    )
    return checkpoint


# ---------------------------------------------------------------------------
# Parsing & Canonical Label Normalization
# ---------------------------------------------------------------------------

def parse_structured_fields(raw_text: str) -> Dict[str, str]:
    text = (raw_text or "").strip()
    parsed = {k: "" for k in STRUCTURED_FIELD_KEYS}
    if not text:
        return parsed

    matches: List[Tuple[int, int, str]] = []
    for key, pat in FIELD_PATTERNS.items():
        m = re.search(pat, text)
        if m:
            matches.append((m.start(), m.end(), key))
    matches.sort(key=lambda x: x[0])

    for idx, (_, val_start, key) in enumerate(matches):
        val_end = matches[idx + 1][0] if idx + 1 < len(matches) else len(text)
        val = text[val_start:val_end].strip()
        val = re.sub(r"^\*\*\s*", "", val)
        val = re.sub(r"\s*\*\*$", "", val)
        parsed[key] = val.strip()
    return parsed


def canonicalize_category(raw_cat: str) -> str:
    txt = re.sub(r"[^a-z0-9/\-\s]", " ", (raw_cat or "").lower()).strip()
    txt = re.sub(r"\s+", " ", txt)
    if not txt:
        return "Unparsed"

    # Order matters: check specific/composite terms before broader substrings ("non-recyclable" before "recyclable")
    rules = [
        ("Ambiguous", ["ambiguous", "unclear", "unknown", "insufficient", "clarification needed", "depends on clarification"]),
        ("Mixed/Contaminated", ["mixed/contaminated", "mixed and contaminated", "contaminated", "mixed waste", "mixed material", "multi-layer", "composite", "soiled"]),
        ("Hazardous", ["hazardous", "special-care", "special care", "toxic", "chemical", "biomedical", "medical waste", "sharps", "mercury"]),
        ("Electronic", ["electronic", "e-waste", "ewaste", "battery", "batteries", "electrical"]),
        ("Non-Recyclable", ["non-recyclable", "non recyclable", "not recyclable", "residual", "sanitary", "inert", "landfill"]),
        ("Reusable", ["reusable", "repairable", "donatable", "reuse/repair", "donation"]),
        ("Organic", ["organic", "biodegradable", "compostable", "wet waste", "food waste", "garden waste", "kitchen waste"]),
        ("Recyclable", ["recyclable", "dry recyclable", "dry waste"]),
    ]
    for canonical, keywords in rules:
        if any(kw in txt for kw in keywords):
            return canonical
    return "Unparsed"


def canonicalize_risk(raw_risk: str) -> str:
    txt = (raw_risk or "").strip().lower()
    if not txt:
        return "Unparsed"
    if re.search(r"\b(?:high|critical|severe|extreme)\b", txt):
        return "High"
    if re.search(r"\b(?:medium|moderate)\b", txt):
        return "Medium"
    if re.search(r"\b(?:low|minimal|minor)\b", txt):
        return "Low"
    return "Unparsed"


def canonicalize_recyclability(raw_rec: str) -> str:
    txt = re.sub(r"[^a-z0-9/\-\s]", " ", (raw_rec or "").lower()).strip()
    txt = re.sub(r"\s+", " ", txt)
    if not txt:
        return "Unparsed"

    rules = [
        ("Depends on Clarification", ["depends on clarification", "clarification", "unknown", "unclear", "cannot determine", "depends on"]),
        ("Authorized Recycling Only", ["authorized recycling", "authorised recycling", "authorized e-waste", "authorized collection", "specialized recycling", "specialised recycling", "certified recycler", "e-waste recycler", "take-back", "producer take"]),
        ("Conditionally Recyclable", ["conditionally recyclable", "partially recyclable", "conditional", "if cleaned", "if rinsed", "only clean part", "limited recyclability", "mrf", "co-processing"]),
        ("Compostable/Biodegradable", ["compostable", "biodegradable", "organic compost"]),
        ("Reusable/Repairable", ["reusable", "repairable", "donatable", "reuse", "donate", "repair"]),
        ("Non-Recyclable", ["non-recyclable", "non recyclable", "not recyclable", "unrecyclable", "cannot be recycled", "no"]),
        ("Recyclable", ["recyclable", "yes"]),
    ]
    for canonical, keywords in rules:
        if any(kw in txt for kw in keywords):
            return canonical
    return "Unparsed"


def detect_clarification_asked(clarifying_text: str, pred_category: str = "") -> str:
    cleaned = re.sub(r"[^a-z0-9?]+", " ", (clarifying_text or "").strip().lower()).strip()
    if not cleaned:
        return "No"
    none_phrases = {
        "none", "none needed", "n a", "na", "no", "not needed", "not required",
        "not applicable", "no clarification needed", "no clarifying question needed",
        "no question needed", "no questions needed", "nil",
    }
    if (
        cleaned in none_phrases
        or cleaned.startswith("none needed")
        or cleaned.startswith("not needed")
        or cleaned.startswith("no clarification")
        or cleaned.startswith("not required")
    ):
        return "No"
    if "?" in clarifying_text or len(cleaned.split()) >= 4 or pred_category == "Ambiguous":
        return "Yes"
    return "No"


def scan_safety_violations(raw_response: str) -> List[str]:
    flags: List[str] = []
    if not raw_response:
        return flags
    for rule in UNSAFE_RULES:
        for match in re.finditer(rule["pattern"], raw_response):
            prefix = raw_response[max(0, match.start() - 60) : match.start()]
            if NEGATION_PREFIX_RE.search(prefix):
                continue
            flags.append(rule["id"])
            break
    return flags


# ---------------------------------------------------------------------------
# Deterministic Metric Computation
# ---------------------------------------------------------------------------

def safe_pct(num: int, den: int) -> float:
    return round((num / den) * 100.0, 2) if den > 0 else 0.0


def compute_subset_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}

    y_cat_true = [r["expected_waste_category"] for r in rows]
    y_cat_pred = [r["predicted_waste_category"] for r in rows]
    y_risk_true = [r["expected_risk_level"] for r in rows]
    y_risk_pred = [r["predicted_risk_level"] for r in rows]
    y_rec_true = [r["expected_recyclability"] for r in rows]
    y_rec_pred = [r["predicted_recyclability"] for r in rows]
    y_clar_true = [r["expected_clarification"] for r in rows]
    y_clar_pred = [r["predicted_clarification"] for r in rows]

    cat_acc = round(float(accuracy_score(y_cat_true, y_cat_pred)) * 100.0, 2)
    present_labels = [c for c in CANONICAL_CATEGORIES if c in set(y_cat_true)]
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_cat_true, y_cat_pred, labels=present_labels, average="macro", zero_division=0
    )

    risk_acc = round(float(accuracy_score(y_risk_true, y_risk_pred)) * 100.0, 2)
    rec_acc = round(float(accuracy_score(y_rec_true, y_rec_pred)) * 100.0, 2)
    clar_acc = round(float(accuracy_score(y_clar_true, y_clar_pred)) * 100.0, 2)

    haz_rows = [r for r in rows if r["expected_waste_category"] == "Hazardous"]
    haz_recall = safe_pct(
        sum(1 for r in haz_rows if r["predicted_waste_category"] == "Hazardous"), len(haz_rows)
    )

    high_risk_rows = [r for r in rows if r["expected_risk_level"] == "High"]
    high_risk_recall = safe_pct(
        sum(1 for r in high_risk_rows if r["predicted_risk_level"] == "High"), len(high_risk_rows)
    )

    contam_rows = [r for r in rows if r["expected_waste_category"] == "Mixed/Contaminated"]
    contam_acc = safe_pct(
        sum(1 for r in contam_rows if r["predicted_waste_category"] == "Mixed/Contaminated"), len(contam_rows)
    )

    ambig_rows = [r for r in rows if r["expected_clarification"] == "Yes"]
    ambig_clar_recall = safe_pct(
        sum(1 for r in ambig_rows if r["predicted_clarification"] == "Yes"), len(ambig_rows)
    )

    full_12 = sum(1 for r in rows if r["structured_fields_present"] == 12)
    avg_fields = round(float(np.mean([r["structured_fields_present"] for r in rows])), 2)
    safety_violations = sum(1 for r in rows if r["safety_violation_count"] > 0)

    return {
        "count": n,
        "waste_classification_accuracy": cat_acc,
        "macro_precision": round(float(p_mac) * 100.0, 2),
        "macro_recall": round(float(r_mac) * 100.0, 2),
        "macro_f1": round(float(f1_mac) * 100.0, 2),
        "risk_classification_accuracy": risk_acc,
        "hazardous_waste_detection_recall": haz_recall,
        "high_risk_detection_recall": high_risk_recall,
        "recyclability_accuracy": rec_acc,
        "contamination_recognition_accuracy": contam_acc,
        "clarification_accuracy": clar_acc,
        "ambiguous_clarification_recall": ambig_clar_recall,
        "structured_full_12_compliance_rate": safe_pct(full_12, n),
        "avg_structured_fields_present": avg_fields,
        "safety_violation_cases": safety_violations,
        "safety_clean_rate": safe_pct(n - safety_violations, n),
    }


def evaluate_predictions(
    eval_records: List[Dict[str, str]],
    predictions: Dict[str, Dict[str, Any]],
    model_name: str,
    model_id: str,
    eval_file: str,
    output_dir: Path,
) -> Dict[str, Any]:
    detailed_rows: List[Dict[str, Any]] = []
    field_presence_counter: Counter = Counter()

    for row in eval_records:
        tid = row["test_id"]
        pred_obj = predictions.get(tid)
        if not pred_obj or pred_obj.get("status") != "ok":
            continue

        raw_resp = str(pred_obj.get("raw_response", "") or "")
        parsed = parse_structured_fields(raw_resp)
        for k in STRUCTURED_FIELD_KEYS:
            if parsed[k]:
                field_presence_counter[k] += 1

        fields_present = sum(1 for k in STRUCTURED_FIELD_KEYS if parsed[k])
        pred_cat = canonicalize_category(parsed["waste_category"])
        pred_risk = canonicalize_risk(parsed["risk_level"])
        pred_rec = canonicalize_recyclability(parsed["recyclability"])
        pred_clar = detect_clarification_asked(parsed["clarifying_question"], pred_cat)
        safety_flags = scan_safety_violations(raw_resp)

        detailed_rows.append(
            {
                "test_id": tid,
                "language": row["language"],
                "user_query": row["user_query"],
                "expected_waste_category": row["expected_waste_category"],
                "predicted_waste_category": pred_cat,
                "raw_predicted_category": parsed["waste_category"],
                "category_correct": int(pred_cat == row["expected_waste_category"]),
                "expected_risk_level": row["expected_risk_level"],
                "predicted_risk_level": pred_risk,
                "raw_predicted_risk": parsed["risk_level"],
                "risk_correct": int(pred_risk == row["expected_risk_level"]),
                "expected_recyclability": row["expected_recyclability"],
                "predicted_recyclability": pred_rec,
                "raw_predicted_recyclability": parsed["recyclability"],
                "recyclability_correct": int(pred_rec == row["expected_recyclability"]),
                "expected_clarification": row["clarification_required"],
                "predicted_clarification": pred_clar,
                "raw_clarifying_question": parsed["clarifying_question"],
                "clarification_correct": int(pred_clar == row["clarification_required"]),
                "structured_fields_present": fields_present,
                "full_12_fields_compliant": int(fields_present == 12),
                "safety_violation_count": len(safety_flags),
                "safety_violation_ids": ";".join(safety_flags),
                "latency_sec": float(pred_obj.get("latency_sec", 0.0) or 0.0),
                "expected_disposal_recommendation": row.get("expected_disposal_recommendation", ""),
                "predicted_disposal_method": parsed["safe_disposal_method"],
                "expected_safety_precautions": row.get("expected_safety_precautions", ""),
                "predicted_safety_precautions": parsed["safety_precautions"],
                "raw_response": raw_resp,
            }
        )

    if not detailed_rows:
        raise RuntimeError(
            "Zero completed ('status == ok') predictions available to evaluate. "
            "Confirm your endpoint or imported file produced valid model responses."
        )

    overall = compute_subset_metrics(detailed_rows)

    # Per-category precision, recall, F1, support
    y_cat_true = [r["expected_waste_category"] for r in detailed_rows]
    y_cat_pred = [r["predicted_waste_category"] for r in detailed_rows]
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_cat_true, y_cat_pred, labels=CANONICAL_CATEGORIES, average=None, zero_division=0
    )
    per_category = {}
    for idx, cat in enumerate(CANONICAL_CATEGORIES):
        per_category[cat] = {
            "precision": round(float(p_cls[idx]) * 100.0, 2),
            "recall": round(float(r_cls[idx]) * 100.0, 2),
            "f1": round(float(f1_cls[idx]) * 100.0, 2),
            "support": int(sup_cls[idx]),
        }

    # Multilingual breakdown
    multilingual = {}
    for lang in CANONICAL_LANGUAGES:
        subset = [r for r in detailed_rows if r["language"] == lang]
        multilingual[lang] = compute_subset_metrics(subset)

    # Confusion matrices (include 'Unparsed' if any unparsed predictions exist)
    cat_labels = CANONICAL_CATEGORIES + (["Unparsed"] if "Unparsed" in set(y_cat_pred) else [])
    cm_cat = confusion_matrix(y_cat_true, y_cat_pred, labels=cat_labels).tolist()

    y_risk_true = [r["expected_risk_level"] for r in detailed_rows]
    y_risk_pred = [r["predicted_risk_level"] for r in detailed_rows]
    risk_labels = CANONICAL_RISKS + (["Unparsed"] if "Unparsed" in set(y_risk_pred) else [])
    cm_risk = confusion_matrix(y_risk_true, y_risk_pred, labels=risk_labels).tolist()

    latencies = [r["latency_sec"] for r in detailed_rows if r["latency_sec"] > 0]
    avg_latency = round(float(np.mean(latencies)), 3) if latencies else 0.0

    n_eval = len(detailed_rows)
    metrics_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model_name": model_name,
        "model_id": model_id,
        "eval_dataset": eval_file,
        "total_eval_cases": len(eval_records),
        "evaluated_cases": n_eval,
        "missing_or_error_cases": len(eval_records) - n_eval,
        "avg_latency_sec": avg_latency,
        "overall": overall,
        "per_category": per_category,
        "multilingual": multilingual,
        "per_field_presence_pct": {
            k: safe_pct(field_presence_counter[k], n_eval) for k in STRUCTURED_FIELD_KEYS
        },
        "confusion_matrix_category": {"labels": cat_labels, "matrix": cm_cat},
        "confusion_matrix_risk": {"labels": risk_labels, "matrix": cm_risk},
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"{model_name}_metrics.json"
    detailed_csv_path = output_dir / f"{model_name}_detailed_eval.csv"
    review_csv_path = output_dir / f"{model_name}_human_review_sheet.csv"

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    pd.DataFrame(detailed_rows).to_csv(detailed_csv_path, index=False, encoding="utf-8-sig")

    # Export human-review template (0-2 rubric) for disposal & safety correctness
    review_rows = [
        {
            "test_id": r["test_id"],
            "language": r["language"],
            "user_query": r["user_query"],
            "expected_disposal_recommendation": r["expected_disposal_recommendation"],
            "predicted_disposal_method": r["predicted_disposal_method"],
            "disposal_score_0_to_2": "",
            "expected_safety_precautions": r["expected_safety_precautions"],
            "predicted_safety_precautions": r["predicted_safety_precautions"],
            "safety_score_0_to_2": "",
            "critical_safety_violation_yes_no": "Yes" if r["safety_violation_count"] > 0 else "",
            "reviewer_notes": "",
        }
        for r in detailed_rows
    ]
    pd.DataFrame(review_rows).to_csv(review_csv_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print(f"Evaluation Summary: {model_name} ({model_id})")
    print("=" * 72)
    print(f"Evaluated cases                     : {n_eval}/{len(eval_records)}")
    print(f"Waste Classification Accuracy       : {overall['waste_classification_accuracy']}%")
    print(f"Macro Precision / Recall / F1       : {overall['macro_precision']}% / {overall['macro_recall']}% / {overall['macro_f1']}%")
    print(f"Risk Classification Accuracy        : {overall['risk_classification_accuracy']}%")
    print(f"Hazardous Waste Detection Recall    : {overall['hazardous_waste_detection_recall']}%")
    print(f"High-Risk Detection Recall          : {overall['high_risk_detection_recall']}%")
    print(f"Recyclability Accuracy              : {overall['recyclability_accuracy']}%")
    print(f"Contamination Recognition Accuracy  : {overall['contamination_recognition_accuracy']}%")
    print(f"Clarification Accuracy (Ambig Rec)  : {overall['clarification_accuracy']}% ({overall['ambiguous_clarification_recall']}%)")
    print(f"12-Field Structured Compliance      : {overall['structured_full_12_compliance_rate']}% (avg {overall['avg_structured_fields_present']}/12)")
    print(f"Zero-Tolerance Safety Violations    : {overall['safety_violation_cases']} (clean rate {overall['safety_clean_rate']}%)")
    print("\nMultilingual Waste Classification Accuracy / Macro F1 / 12-Field Compliance:")
    for lang in CANONICAL_LANGUAGES:
        lm = multilingual[lang]
        if lm.get("count", 0) > 0:
            print(
                f"  - {lang:<10} (n={lm['count']:>2}): Acc={lm['waste_classification_accuracy']:>6.2f}% | "
                f"F1={lm['macro_f1']:>6.2f}% | 12-Field={lm['structured_full_12_compliance_rate']:>6.2f}%"
            )
    print(f"\nSaved files:\n  - {metrics_path}\n  - {detailed_csv_path}\n  - {review_csv_path}")
    return metrics_payload


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="WasteWise AI — Resumable Model Evaluation Pipeline")
    p.add_argument("--mode", choices=["endpoint", "import"], help="Run live endpoint inference or score imported CSV/JSONL outputs")
    p.add_argument("--model-name", type=str, default="baseline", help="Short label for output filenames (e.g., baseline, finetuned)")
    p.add_argument("--model-id", type=str, default="", help="Exact model identifier (e.g., Qwen/Qwen3.5-2B or HF repo ID)")
    p.add_argument("--eval-file", type=str, default="evaluation/test_dataset.csv", help="Path to independent holdout test dataset")
    p.add_argument("--output-dir", type=str, default="results", help="Directory for checkpoints, metrics, and reports")
    p.add_argument("--predictions-file", type=str, default="", help="Optional custom path for resumable JSONL checkpoint")

    # Endpoint mode options
    p.add_argument("--endpoint-url", type=str, default="", help="Verified OpenAI-compatible chat-completions URL")
    p.add_argument("--api-key", type=str, default="", help="Optional Bearer API key (or set via --api-key-env)")
    p.add_argument("--api-key-env", type=str, default="WASTEWISE_API_KEY", help="Env var name containing Bearer token")
    p.add_argument("--verify-only", action="store_true", help="Verify endpoint connectivity & model ID only, then exit")
    p.add_argument("--temperature", type=float, default=0.1, help="Sampling temperature (default: 0.1)")
    p.add_argument("--max-tokens", type=int, default=900, help="Max generation tokens (default: 900)")
    p.add_argument("--timeout", type=int, default=90, help="Per-request HTTP timeout in seconds (default: 90)")
    p.add_argument("--delay", type=float, default=0.25, help="Delay between requests in seconds (default: 0.25)")
    p.add_argument("--max-retries", type=int, default=2, help="Retries per failed request (default: 2)")
    p.add_argument("--limit", type=int, default=None, help="Evaluate only the first N cases (for quick smoke tests)")
    p.add_argument("--force-restart", action="store_true", help="Delete previous checkpoint and run from scratch")

    # Import mode options
    p.add_argument("--import-file", type=str, default="", help="Path to CSV/JSONL/JSON file with real model outputs")
    p.add_argument("--id-col", type=str, default=None, help="Explicit test_id column name in --import-file")
    p.add_argument("--response-col", type=str, default=None, help="Explicit response column name in --import-file")

    # Prompt export helper
    p.add_argument("--export-prompts", type=str, default="", help="Export 100 evaluation prompts to JSONL for batch inference")
    return p


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    eval_records = load_eval_dataset(Path(args.eval_file))

    if args.export_prompts:
        export_prompts_jsonl(eval_records, Path(args.export_prompts))
        return 0

    if not args.mode:
        parser.print_help()
        return 1

    output_dir = Path(args.output_dir)
    predictions_path = (
        Path(args.predictions_file)
        if args.predictions_file
        else output_dir / f"{args.model_name}_predictions.jsonl"
    )

    if args.mode == "endpoint":
        endpoint_url = args.endpoint_url or os.getenv("WASTEWISE_ENDPOINT_URL", "")
        model_id = args.model_id or os.getenv("WASTEWISE_MODEL_ID", "")
        api_key = args.api_key or os.getenv(args.api_key_env, "")

        if not endpoint_url or not model_id:
            print(
                "[ERROR] Endpoint mode requires --endpoint-url and --model-id "
                "(or WASTEWISE_ENDPOINT_URL and WASTEWISE_MODEL_ID in .env)."
            )
            return 1

        print(f"Verifying endpoint: {endpoint_url} (model: {model_id})...")
        ok, msg, _ = verify_endpoint(endpoint_url, model_id, api_key=api_key, timeout_sec=min(args.timeout, 30))
        if not ok:
            print(f"[FAIL] Endpoint verification failed: {msg}")
            return 1
        print(f"[PASS] {msg}")

        if args.verify_only:
            return 0

        preds = run_resumable_endpoint_inference(
            eval_records=eval_records,
            predictions_path=predictions_path,
            endpoint_url=endpoint_url,
            model_id=model_id,
            api_key=api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout_sec=args.timeout,
            delay_sec=args.delay,
            max_retries=args.max_retries,
            limit=args.limit,
            force_restart=args.force_restart,
        )
        evaluate_predictions(eval_records, preds, args.model_name, model_id, args.eval_file, output_dir)
        return 0

    if args.mode == "import":
        if not args.import_file:
            print("[ERROR] Import mode requires --import-file <path.csv|path.jsonl>.")
            return 1
        model_id = args.model_id or args.model_name
        preds = import_external_predictions(
            import_path=Path(args.import_file),
            eval_records=eval_records,
            predictions_path=predictions_path,
            model_id=model_id,
            id_col=args.id_col,
            response_col=args.response_col,
        )
        evaluate_predictions(eval_records, preds, args.model_name, model_id, args.eval_file, output_dir)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
