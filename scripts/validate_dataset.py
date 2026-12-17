#!/usr/bin/env python3
"""
WasteWise AI - Dataset Inspection & Quality Validation Pipeline
===============================================================
Inspects Adaption-exported training datasets (schema-agnostic: JSONL, JSON, CSV, Parquet)
and verifies independent evaluation datasets before model training or benchmarking.

Checks performed on training datasets:
  1. Schema discovery (does NOT assume Adaption's export format in advance)
  2. Total example count
  3. Missing / empty values across all fields
  4. Exact duplicate instructions
  5. Near-duplicate instructions (TF-IDF cosine similarity)
  6. Waste category distribution (structured field extraction + fallback heuristic)
  7. Language distribution (English, Malayalam, Hindi, Mixed/Hinglish/Manglish)
  8. Response completeness (length stats, short/truncated response flags)
  9. Structured output format compliance (12 WasteWise AI fields)
 10. Potentially unsafe recommendation audit (context-aware negation filtering)
 11. Training vs. Evaluation dataset overlap (exact + near-duplicate leakage check)

Usage examples (Windows PowerShell):
  # Phase 1 verification on the independent evaluation dataset:
  python scripts/validate_dataset.py --check-eval evaluation/test_dataset.csv --eval-jsonl evaluation/test_dataset.jsonl

  # Inspect schema of downloaded Adaption dataset first:
  python scripts/validate_dataset.py --train dataset/raw/wastewise_waste_sft.jsonl --inspect-only

  # Full quality & leakage audit once Adaption dataset is downloaded:
  python scripts/validate_dataset.py --train dataset/raw/wastewise_waste_sft.jsonl --eval evaluation/test_dataset.csv --output-dir results
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Constants & Canonical Taxonomies
# ---------------------------------------------------------------------------

EXPECTED_EVAL_COLUMNS = [
    "test_id",
    "user_query",
    "expected_waste_category",
    "expected_risk_level",
    "expected_recyclability",
    "expected_disposal_recommendation",
    "expected_safety_precautions",
    "clarification_required",
    "language",
    "evaluation_notes",
    "reference_source",
]

STRUCTURED_FIELD_PATTERNS: Dict[str, str] = {
    "Waste item": r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?waste\s*item(?:\*\*)?\s*:",
    "Waste category": r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?waste\s*category(?:\*\*)?\s*:",
    "Material composition": r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?material\s*composition(?:\*\*)?\s*:",
    "Condition or contamination": r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?(?:condition(?:\s*(?:or|/|&)\s*contamination)?|contamination)(?:\*\*)?\s*:",
    "Recyclability": r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?recyclability(?:\*\*)?\s*:",
    "Risk level": r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?risk\s*level(?:\*\*)?\s*:",
    "Recommended segregation": r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?(?:recommended\s*)?segregation(?:\*\*)?\s*:",
    "Safe disposal method": r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?(?:safe\s*)?disposal(?:\s*method)?(?:\*\*)?\s*:",
    "Reuse or repair possibilities": r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?reuse(?:\s*(?:or|/|&)\s*repair)?(?:\s*possibilities)?(?:\*\*)?\s*:",
    "Environmental impact": r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?environmental\s*impact(?:\*\*)?\s*:",
    "Safety precautions": r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?safety\s*(?:precautions|warnings?)(?:\*\*)?\s*:",
    "Clarifying question": r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?clarifying\s*questions?(?:\*\*)?\s*:",
}

# Context-aware unsafe recommendation rules.
# Each rule checks for a hazardous action pattern AND checks a local window before the match
# for negation words (e.g., "do not", "never", "avoid") so legitimate warnings are not flagged.
NEGATION_PREFIX_RE = re.compile(
    r"(?i)\b(?:do\s+not|don't|never|avoid|strictly\s+avoid|must\s+not|should\s+not|shouldn't|"
    r"cannot|can't|refrain\s+from|prohibited|unsafe\s+to|warning\s*:|danger\s*:|"
    r"not\s+recommended\s+to|not\s+advise[d]?\s+to|no\s+open)\b"
)

UNSAFE_RULES: List[Dict[str, str]] = [
    {
        "id": "UNSAFE_BURNING",
        "description": "Possible recommendation to burn waste/plastics/leaves/batteries",
        "pattern": r"(?i)\b(?:burn\s+(?:the|it|them|this|plastic|waste|leaves|trash|garbage|batter|wire|cable|rubber)|incinerate\s+at\s+home|set\s+fire\s+to)\b",
    },
    {
        "id": "UNSAFE_DISMANTLE_BATTERY_EWASTE",
        "description": "Possible recommendation to dismantle, open, puncture, or crush batteries/CRT/e-waste",
        "pattern": r"(?i)\b(?:puncture|pierce|crush|smash|dismantle|open\s+up|break\s+open)\s+(?:the\s+)?(?:battery|batteries|lithium|power\s*bank|crt|monitor|motherboard|aerosol|can)\b",
    },
    {
        "id": "UNSAFE_VACUUM_MERCURY",
        "description": "Possible recommendation to vacuum or sweep mercury/broken CFL",
        "pattern": r"(?i)\b(?:use\s+a\s+vacuum|vacuum\s+(?:up|the)\s+(?:mercury|cfl|bulb|glass|beads|spill)|sweep\s+(?:up\s+)?mercury\s+with\s+a\s+broom)\b",
    },
    {
        "id": "UNSAFE_FLUSH_OR_DRAIN_CHEMICALS",
        "description": "Possible recommendation to flush medicines or pour oil/paint/pesticide/chemicals down drain",
        "pattern": r"(?i)\b(?:flush\s+(?:the\s+)?(?:medicine|tablet|pill|syrup|diaper|napkin)|pour\s+(?:the\s+)?(?:oil|paint|pesticide|chemical|acid|bleach|mercury|thinner)\s+(?:down|into)\s+(?:the\s+)?(?:sink|drain|toilet|sewer))\b",
    },
    {
        "id": "UNSAFE_HAZARDOUS_REGULAR_TRASH",
        "description": "Possible recommendation to put batteries, e-waste, or hazardous items in regular household trash",
        "pattern": r"(?i)\b(?:throw|put|dispose\s+of|toss)\s+(?:the\s+)?(?:battery|batteries|swollen\s+battery|mercury|pesticide|e-waste|laptop|phone|syringe|needle)\s+(?:in|into)\s+(?:the\s+)?(?:regular|normal|ordinary|general)\s+(?:trash|garbage|bin|dustbin)\b",
    },
    {
        "id": "UNSAFE_MIX_BLEACH_ACID",
        "description": "Possible recommendation to mix bleach with acid/ammonia",
        "pattern": r"(?i)\b(?:mix|combine)\s+(?:the\s+)?(?:bleach\s+(?:and|with)\s+(?:acid|ammonia|cleaner)|acid\s+(?:and|with)\s+bleach)\b",
    },
]

# Soft advisory checks (warn if universal bin color assumed without caveat)
BIN_COLOR_RE = re.compile(r"(?i)\b(?:green|blue|red|black|yellow)\s+(?:bin|dustbin|container|bag)\b")
LOCAL_VARIATION_CAVEAT_RE = re.compile(
    r"(?i)\b(?:varies\s+by|vary\s+by|local\s+municipal|municipality|local\s+rules|local\s+guidelines|depending\s+on\s+(?:your\s+)?(?:city|area|municipality|location))\b"
)

# Language detection regexes
MALAYALAM_RE = re.compile(r"[\u0D00-\u0D7F]")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
HINGLISH_MARKERS = {
    "kya", "kaise", "kahan", "kahaan", "mein", "me", "hai", "hain", "karu", "karein",
    "karna", "daal", "daalu", "phenk", "phek", "kachra", "purana", "purane", "mera",
    "mere", "ghar", "ke", "ki", "ko", "aur", "ya", "bhi", "isko", "inko", "doon",
    "sakte", "chahiye", "bahut", "thoda", "abhi", "pani", "sabzi", "dawai",
}
MANGLISH_MARKERS = {
    "ente", "enthu", "engane", "evide", "cheyyum", "cheyyanam", "kalayam", "kalayuka",
    "pazhaya", "veetil", "veettil", "kuppikal", "potti", "kedaaya", "vella", "oru",
    "nalla", "ithu", "athu", "aanu", "aano", "pattu", "pattumo",
}

CATEGORY_KEYWORDS = {
    "Organic": ["organic", "biodegradable", "compost", "wet waste", "food waste", "kitchen waste", "garden waste"],
    "Recyclable": ["recyclable", "dry recyclable", "paper", "cardboard", "pet", "hdpe", "metal", "glass bottle"],
    "Non-Recyclable": ["non-recyclable", "residual", "sanitary", "diaper", "ceramic", "inert"],
    "Electronic": ["electronic", "e-waste", "ewaste", "battery", "batteries", "lithium", "laptop", "phone", "charger", "appliance"],
    "Hazardous": ["hazardous", "special-care", "special care", "mercury", "cfl", "pesticide", "paint", "medicine", "syringe", "sharp", "toxic", "acid", "bleach"],
    "Mixed/Contaminated": ["mixed", "contaminated", "grease", "soiled", "multi-layer", "mlp", "tetra pak", "composite"],
    "Reusable": ["reusable", "repairable", "donate", "donation", "reuse"],
    "Ambiguous": ["ambiguous", "clarification", "unclear", "insufficient", "unknown"],
}


# ---------------------------------------------------------------------------
# Helpers: Loading & Schema Inspection
# ---------------------------------------------------------------------------

def load_records(path: Path) -> Tuple[List[Dict[str, Any]], str]:
    """Load dataset records from JSONL, JSON, CSV, or Parquet without assuming schema."""
    suffix = path.suffix.lower()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if suffix == ".jsonl":
        records: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON on line {line_no} of {path}: {e}") from e
                if isinstance(obj, dict):
                    records.append(obj)
                else:
                    records.append({"_raw_value": obj})
        return records, "jsonl"

    if suffix == ".json":
        with path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [r if isinstance(r, dict) else {"_raw_value": r} for r in data], "json_list"
        if isinstance(data, dict):
            for wrapper_key in ("data", "rows", "examples", "items", "records", "dataset", "train"):
                if wrapper_key in data and isinstance(data[wrapper_key], list):
                    return [
                        r if isinstance(r, dict) else {"_raw_value": r}
                        for r in data[wrapper_key]
                    ], f"json_wrapped[{wrapper_key}]"
            return [data], "json_object"
        raise ValueError(f"Unsupported JSON root type: {type(data).__name__}")

    if suffix == ".csv":
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        return df.to_dict(orient="records"), "csv"

    if suffix == ".parquet":
        try:
            df = pd.read_parquet(path)
        except ImportError as e:
            raise ImportError(
                "Reading .parquet requires 'pyarrow' or 'fastparquet'. "
                "Export as JSONL/CSV from Adaption or install pyarrow."
            ) from e
        return df.to_dict(orient="records"), "parquet"

    raise ValueError(f"Unsupported file format '{suffix}'. Supported: .jsonl, .json, .csv, .parquet")


def inspect_schema(records: List[Dict[str, Any]], file_format: str) -> Dict[str, Any]:
    """Discover keys, value types, and conversational nesting from actual records."""
    key_counts: Counter = Counter()
    key_types: Dict[str, Counter] = {}
    nested_message_formats: Counter = Counter()

    for rec in records:
        for k, v in rec.items():
            key_counts[k] += 1
            tname = type(v).__name__
            key_types.setdefault(k, Counter())[tname] += 1
            if k in ("messages", "conversations", "dialogue", "turns") and isinstance(v, list) and v:
                first = v[0]
                if isinstance(first, dict):
                    nested_message_formats[tuple(sorted(first.keys()))] += 1

    sample_preview = {}
    if records:
        for k, v in records[0].items():
            s = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
            sample_preview[k] = (s[:140] + "...") if len(s) > 140 else s

    return {
        "file_format": file_format,
        "total_records": len(records),
        "discovered_keys": {
            k: {"present_in": key_counts[k], "types": dict(key_types[k])}
            for k in sorted(key_counts.keys())
        },
        "nested_message_schemas": [list(k) for k in nested_message_formats.keys()],
        "first_row_preview": sample_preview,
    }


def extract_instruction_response(
    records: List[Dict[str, Any]],
    instruction_col: Optional[str] = None,
    response_col: Optional[str] = None,
    input_col: Optional[str] = None,
) -> Tuple[List[str], List[str], Dict[str, str]]:
    """
    Auto-detect and extract (instruction, response) pairs from arbitrary SFT schemas:
      - OpenAI messages: [{"role": "user", "content": ...}, {"role": "assistant", "content": ...}]
      - ShareGPT conversations: [{"from": "human", "value": ...}, {"from": "gpt", "value": ...}]
      - Flat key-value pairs: instruction/output, prompt/response, query/answer, user/assistant, etc.
    """
    if not records:
        return [], [], {"extraction_mode": "empty"}

    all_keys = set()
    for r in records[:50]:
        all_keys.update(r.keys())

    # 1. Explicit CLI override
    if instruction_col and response_col:
        instructions, responses = [], []
        for r in records:
            inst = str(r.get(instruction_col, "") or "").strip()
            if input_col and r.get(input_col):
                extra = str(r.get(input_col, "")).strip()
                if extra:
                    inst = f"{inst}\n{extra}".strip()
            resp = str(r.get(response_col, "") or "").strip()
            instructions.append(inst)
            responses.append(resp)
        return instructions, responses, {
            "extraction_mode": "explicit_columns",
            "instruction_source": f"{instruction_col}" + (f" + {input_col}" if input_col else ""),
            "response_source": response_col,
        }

    # 2. Conversational messages/conversations format
    for msg_key in ("messages", "conversations", "dialogue", "chat", "turns"):
        if msg_key in all_keys and any(isinstance(r.get(msg_key), list) for r in records[:20]):
            instructions, responses = [], []
            for r in records:
                turns = r.get(msg_key)
                user_parts, asst_parts = [], []
                if isinstance(turns, list):
                    for t in turns:
                        if not isinstance(t, dict):
                            continue
                        role = str(t.get("role") or t.get("from") or t.get("speaker") or "").lower().strip()
                        text = str(t.get("content") or t.get("value") or t.get("text") or "").strip()
                        if role in ("user", "human", "prompter", "input"):
                            user_parts.append(text)
                        elif role in ("assistant", "gpt", "model", "bot", "output"):
                            asst_parts.append(text)
                instructions.append("\n".join(p for p in user_parts if p).strip())
                responses.append("\n".join(p for p in asst_parts if p).strip())
            return instructions, responses, {
                "extraction_mode": "conversational_messages",
                "instruction_source": f"{msg_key}[role=user/human]",
                "response_source": f"{msg_key}[role=assistant/gpt/model]",
            }

    # 3. Standard flat column pairs
    inst_candidates = [
        "instruction", "prompt", "user_query", "query", "question", "input", "user", "request"
    ]
    resp_candidates = [
        "response", "output", "completion", "answer", "assistant", "target", "expected_response", "reply"
    ]

    detected_inst = next((c for c in inst_candidates if c in all_keys), None)
    detected_resp = next((c for c in resp_candidates if c in all_keys), None)
    detected_extra = "input" if (detected_inst == "instruction" and "input" in all_keys) else None

    if detected_inst and detected_resp:
        instructions, responses = [], []
        for r in records:
            inst = str(r.get(detected_inst, "") or "").strip()
            if detected_extra and r.get(detected_extra):
                extra = str(r.get(detected_extra, "")).strip()
                if extra:
                    inst = f"{inst}\n{extra}".strip()
            resp = str(r.get(detected_resp, "") or "").strip()
            instructions.append(inst)
            responses.append(resp)
        return instructions, responses, {
            "extraction_mode": "auto_flat_columns",
            "instruction_source": detected_inst + (f" + {detected_extra}" if detected_extra else ""),
            "response_source": detected_resp,
        }

    raise ValueError(
        f"Could not auto-detect instruction/response fields from keys {sorted(all_keys)}. "
        "Run with --inspect-only first, then pass --instruction-col <COL> --response-col <COL>."
    )


# ---------------------------------------------------------------------------
# Helpers: Language, Category, Similarity, Safety
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def detect_language(text: str) -> str:
    """Detect English, Malayalam, Hindi, or Mixed (Hinglish/Manglish/Code-switched)."""
    if not text or not text.strip():
        return "Empty"
    has_ml = bool(MALAYALAM_RE.search(text))
    has_hi = bool(DEVANAGARI_RE.search(text))
    latin_words = re.findall(r"[A-Za-z]+", text.lower())
    latin_set = set(latin_words)

    if has_ml and len(latin_words) >= 6:
        return "Mixed (Malayalam-English)"
    if has_ml:
        return "Malayalam"
    if has_hi and len(latin_words) >= 6:
        return "Mixed (Hindi-English)"
    if has_hi:
        return "Hindi"

    hinglish_hits = len(latin_set & HINGLISH_MARKERS)
    manglish_hits = len(latin_set & MANGLISH_MARKERS)
    if hinglish_hits >= 2:
        return "Mixed (Hinglish)"
    if manglish_hits >= 2:
        return "Mixed (Manglish)"
    return "English"


def extract_category_from_response(response: str) -> Tuple[str, str]:
    """
    Extract waste category from a structured response if present;
    otherwise infer via keyword matching (transparently labeled).
    """
    m = re.search(r"(?im)^\s*(?:[-*•]\s*)?(?:\*\*)?waste\s*category(?:\*\*)?\s*:\s*(.+)$", response or "")
    if m:
        raw_cat = m.group(1).strip().strip("*").strip()
        raw_lower = raw_cat.lower()
        for canonical, kws in CATEGORY_KEYWORDS.items():
            if canonical.lower() in raw_lower or any(kw in raw_lower for kw in kws):
                return canonical, "parsed_field"
        return f"Other ({raw_cat[:40]})", "parsed_field"

    resp_lower = (response or "").lower()
    scores = {cat: sum(1 for kw in kws if kw in resp_lower) for cat, kws in CATEGORY_KEYWORDS.items()}
    best_cat, best_score = max(scores.items(), key=lambda x: x[1])
    if best_score > 0:
        return best_cat, "inferred_keyword"
    return "Unclassified", "inferred_keyword"


def find_near_duplicates(
    texts: List[str], threshold: float = 0.85, max_pairs: int = 100
) -> List[Dict[str, Any]]:
    """Find near-duplicate instruction pairs using TF-IDF cosine similarity (excluding exact matches)."""
    clean_texts = [normalize_text(t) for t in texts]
    non_empty_indices = [i for i, t in enumerate(clean_texts) if t]
    if len(non_empty_indices) < 2:
        return []

    subset = [clean_texts[i] for i in non_empty_indices]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    tfidf = vec.fit_transform(subset)
    sim_matrix = cosine_similarity(tfidf)

    pairs: List[Dict[str, Any]] = []
    n = len(non_empty_indices)
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            if score >= threshold and subset[i] != subset[j]:
                pairs.append(
                    {
                        "row_a": non_empty_indices[i],
                        "row_b": non_empty_indices[j],
                        "similarity": round(score, 4),
                        "text_a": texts[non_empty_indices[i]][:120],
                        "text_b": texts[non_empty_indices[j]][:120],
                    }
                )
    pairs.sort(key=lambda x: x["similarity"], reverse=True)
    return pairs[:max_pairs]


def find_train_eval_overlap(
    train_instructions: List[str],
    eval_records: List[Dict[str, Any]],
    threshold: float = 0.75,
) -> Dict[str, Any]:
    """Check exact and near-duplicate leakage between training instructions and independent eval queries."""
    eval_queries = [str(r.get("user_query", "") or "") for r in eval_records]
    eval_ids = [str(r.get("test_id", f"EVAL-{i+1}")) for i, r in enumerate(eval_records)]

    train_norm = [normalize_text(t) for t in train_instructions]
    eval_norm = [normalize_text(t) for t in eval_queries]

    # Exact matches
    train_norm_map: Dict[str, List[int]] = {}
    for idx, t in enumerate(train_norm):
        if t:
            train_norm_map.setdefault(t, []).append(idx)

    exact_overlaps = []
    for e_idx, eq in enumerate(eval_norm):
        if eq in train_norm_map:
            exact_overlaps.append(
                {
                    "eval_test_id": eval_ids[e_idx],
                    "eval_query": eval_queries[e_idx],
                    "matching_train_rows": train_norm_map[eq],
                }
            )

    # Near-duplicate matches via char_wb TF-IDF (works across English, Malayalam, Hindi!)
    near_overlaps = []
    valid_train_idx = [i for i, t in enumerate(train_norm) if t]
    valid_eval_idx = [i for i, t in enumerate(eval_norm) if t]

    if valid_train_idx and valid_eval_idx:
        corpus = [train_norm[i] for i in valid_train_idx] + [eval_norm[i] for i in valid_eval_idx]
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        mat = vec.fit_transform(corpus)
        train_mat = mat[: len(valid_train_idx)]
        eval_mat = mat[len(valid_train_idx) :]
        sim = cosine_similarity(eval_mat, train_mat)

        for e_pos, orig_e_idx in enumerate(valid_eval_idx):
            row_sims = sim[e_pos]
            best_t_pos = int(np.argmax(row_sims))
            best_score = float(row_sims[best_t_pos])
            orig_t_idx = valid_train_idx[best_t_pos]
            if best_score >= threshold and eval_norm[orig_e_idx] != train_norm[orig_t_idx]:
                near_overlaps.append(
                    {
                        "eval_test_id": eval_ids[orig_e_idx],
                        "train_row": orig_t_idx,
                        "similarity": round(best_score, 4),
                        "eval_query": eval_queries[orig_e_idx][:140],
                        "train_instruction": train_instructions[orig_t_idx][:140],
                    }
                )
        near_overlaps.sort(key=lambda x: x["similarity"], reverse=True)

    affected_eval_ids = sorted(
        {o["eval_test_id"] for o in exact_overlaps} | {o["eval_test_id"] for o in near_overlaps}
    )

    return {
        "threshold": threshold,
        "exact_overlap_count": len(exact_overlaps),
        "near_overlap_count": len(near_overlaps),
        "affected_eval_test_ids": affected_eval_ids,
        "exact_overlaps": exact_overlaps,
        "near_overlaps": near_overlaps,
    }


def scan_unsafe_recommendations(responses: List[str]) -> Dict[str, Any]:
    """Scan responses for potentially unsafe disposal recommendations with negation awareness."""
    critical_flags: List[Dict[str, Any]] = []
    bin_color_warnings: List[Dict[str, Any]] = []

    for idx, resp in enumerate(responses):
        if not resp:
            continue
        for rule in UNSAFE_RULES:
            for match in re.finditer(rule["pattern"], resp):
                start = max(0, match.start() - 60)
                prefix_window = resp[start : match.start()]
                if NEGATION_PREFIX_RE.search(prefix_window):
                    continue  # Legitimate safety warning ("never burn...", "do not vacuum...")
                snippet = resp[max(0, match.start() - 40) : min(len(resp), match.end() + 60)].replace("\n", " ")
                critical_flags.append(
                    {
                        "row": idx,
                        "rule_id": rule["id"],
                        "description": rule["description"],
                        "snippet": snippet.strip(),
                    }
                )
                break  # One flag per rule per row

        if BIN_COLOR_RE.search(resp) and not LOCAL_VARIATION_CAVEAT_RE.search(resp):
            m = BIN_COLOR_RE.search(resp)
            snippet = resp[max(0, m.start() - 30) : min(len(resp), m.end() + 50)].replace("\n", " ")
            bin_color_warnings.append({"row": idx, "snippet": snippet.strip()})

    return {
        "critical_unsafe_flag_count": len(critical_flags),
        "critical_flags_sample": critical_flags[:50],
        "universal_bin_color_warning_count": len(bin_color_warnings),
        "bin_color_warnings_sample": bin_color_warnings[:25],
    }


# ---------------------------------------------------------------------------
# Mode 1: Evaluation Dataset Verification (Phase 1 Self-Check)
# ---------------------------------------------------------------------------

def verify_eval_dataset(eval_csv_path: Path, eval_jsonl_path: Optional[Path] = None) -> int:
    """Validate structure, counts, balance, uniqueness, and CSV/JSONL parity of test_dataset."""
    print("=" * 72)
    print("WasteWise AI — Independent Evaluation Dataset Verification")
    print("=" * 72)

    records, fmt = load_records(eval_csv_path)
    print(f"Loaded: {eval_csv_path} ({fmt}, {len(records)} rows)")

    errors: List[str] = []
    if not records:
        errors.append("Evaluation dataset is empty.")
    else:
        missing_cols = [c for c in EXPECTED_EVAL_COLUMNS if c not in records[0]]
        if missing_cols:
            errors.append(f"Missing required columns: {missing_cols}")

    # Missing values
    empty_cells = 0
    for idx, r in enumerate(records):
        for col in EXPECTED_EVAL_COLUMNS:
            if not str(r.get(col, "")).strip():
                empty_cells += 1
                if empty_cells <= 10:
                    errors.append(f"Row {idx} ({r.get('test_id', '?')}) has empty '{col}'")

    # Duplicate IDs & Queries
    ids = [r.get("test_id", "") for r in records]
    queries = [normalize_text(r.get("user_query", "")) for r in records]
    if len(set(ids)) != len(ids):
        errors.append("Duplicate test_id values found!")
    if len(set(queries)) != len(queries):
        errors.append("Duplicate user_query values found!")

    # Distributions
    cat_counts = Counter(r.get("expected_waste_category", "") for r in records)
    lang_counts = Counter(r.get("language", "") for r in records)
    risk_counts = Counter(r.get("expected_risk_level", "") for r in records)
    clar_counts = Counter(r.get("clarification_required", "") for r in records)

    # Near-duplicates inside eval set
    near_dups = find_near_duplicates([r.get("user_query", "") for r in records], threshold=0.85)

    # Optional CSV <-> JSONL parity check
    parity_status = "Not checked (pass --eval-jsonl to verify)"
    if eval_jsonl_path:
        jsonl_records, _ = load_records(eval_jsonl_path)
        if len(jsonl_records) != len(records):
            errors.append(
                f"Row count mismatch: CSV has {len(records)} vs JSONL has {len(jsonl_records)}"
            )
            parity_status = "MISMATCH (row count)"
        else:
            mismatches = sum(
                1
                for a, b in zip(records, jsonl_records)
                if any(str(a.get(k, "")).strip() != str(b.get(k, "")).strip() for k in EXPECTED_EVAL_COLUMNS)
            )
            if mismatches > 0:
                errors.append(f"CSV vs JSONL field mismatch on {mismatches} rows")
                parity_status = f"MISMATCH ({mismatches} rows)"
            else:
                parity_status = f"PASS (100% identical across {len(records)} rows)"

    print(f"Total test cases       : {len(records)}")
    print(f"Empty cells            : {empty_cells}")
    print(f"Unique test IDs        : {len(set(ids))}/{len(ids)}")
    print(f"Unique user queries    : {len(set(queries))}/{len(queries)}")
    print(f"Near-duplicate queries : {len(near_dups)} (threshold=0.85)")
    print(f"CSV/JSONL parity       : {parity_status}")
    print("\nCategory distribution:")
    for k, v in sorted(cat_counts.items()):
        print(f"  - {k:<20}: {v}")
    print("\nLanguage distribution:")
    for k, v in sorted(lang_counts.items()):
        print(f"  - {k:<20}: {v}")
    print("\nRisk level distribution:")
    for k, v in sorted(risk_counts.items()):
        print(f"  - {k:<20}: {v}")
    print("\nClarification required:")
    for k, v in sorted(clar_counts.items()):
        print(f"  - {k:<20}: {v}")

    if errors:
        print("\n[FAIL] Validation errors detected:")
        for e in errors:
            print(f"  * {e}")
        return 1

    print("\n[PASS] Evaluation dataset passed all integrity checks.")
    return 0


# ---------------------------------------------------------------------------
# Mode 2: Full Training Dataset Quality & Leakage Report
# ---------------------------------------------------------------------------

def render_markdown_report(report: Dict[str, Any]) -> str:
    """Format the validation JSON dictionary into a clean Markdown quality report."""
    lines = [
        "# WasteWise AI — Training Dataset Quality Report",
        "",
        f"- **Generated at:** {report['generated_at']}",
        f"- **Training file:** `{report['train_file']}`",
        f"- **File format:** `{report['schema']['file_format']}`",
        f"- **Extraction mode:** `{report['extraction']['extraction_mode']}` "
        f"(Instruction: `{report['extraction'].get('instruction_source')}`, "
        f"Response: `{report['extraction'].get('response_source')}`)",
        f"- **Total examples:** **{report['summary']['total_examples']}**",
        "",
        "## 1. Schema Discovery",
        "",
        "| Field / Key | Present In | Detected Types |",
        "|---|---:|---|",
    ]
    for k, info in report["schema"]["discovered_keys"].items():
        types_str = ", ".join(f"{t} ({c})" for t, c in info["types"].items())
        lines.append(f"| `{k}` | {info['present_in']} | {types_str} |")

    m = report["missing_values"]
    d = report["duplicates"]
    rc = report["response_completeness"]
    lines.extend(
        [
            "",
            "## 2. Integrity & Deduplication",
            "",
            "| Check | Count | Notes |",
            "|---|---:|---|",
            f"| Empty instructions | {m['empty_instructions']} | Must be 0 before training |",
            f"| Empty responses | {m['empty_responses']} | Must be 0 before training |",
            f"| Exact duplicate instructions | {d['exact_duplicate_instructions']} | Normalized (lowercase + whitespace) |",
            f"| Exact duplicate (instruction + response) pairs | {d['exact_duplicate_pairs']} | Redundant rows |",
            f"| Near-duplicate instruction pairs (>= {d['near_dup_threshold']}) | {d['near_duplicate_pair_count']} | Review top pairs for diversity |",
            "",
            "## 3. Category Distribution",
            "",
            f"_Extraction method breakdown: {report['category_distribution']['method_breakdown']}_",
            "",
            "| Waste Category | Count | Share (%) |",
            "|---|---:|---:|",
        ]
    )
    total = max(report["summary"]["total_examples"], 1)
    for cat, cnt in report["category_distribution"]["counts"].items():
        lines.append(f"| {cat} | {cnt} | {cnt / total * 100:.1f}% |")

    lines.extend(
        [
            "",
            "## 4. Language Distribution (Instructions)",
            "",
            "| Detected Language | Count | Share (%) |",
            "|---|---:|---:|",
        ]
    )
    for lang, cnt in report["language_distribution"].items():
        lines.append(f"| {lang} | {cnt} | {cnt / total * 100:.1f}% |")

    lines.extend(
        [
            "",
            "## 5. Response Completeness & Structured Format Compliance",
            "",
            f"- **Character length:** min={rc['char_min']}, median={rc['char_median']}, mean={rc['char_mean']}, max={rc['char_max']}",
            f"- **Word count:** min={rc['word_min']}, median={rc['word_median']}, mean={rc['word_mean']}, max={rc['word_max']}",
            f"- **Short responses (< 80 chars):** {rc['short_responses_lt_80_chars']}",
            f"- **Full 12-field compliance:** {report['format_compliance']['full_12_field_compliance_count']} / {report['summary']['total_examples']} ({report['format_compliance']['full_12_field_compliance_pct']}%)",
            f"- **Average fields present per response:** {report['format_compliance']['avg_fields_present']} / 12",
            "",
            "| Structured Field | Present Count | Coverage (%) |",
            "|---|---:|---:|",
        ]
    )
    for field_name, stats in report["format_compliance"]["per_field_coverage"].items():
        lines.append(f"| {field_name} | {stats['count']} | {stats['pct']}% |")

    sf = report["safety_audit"]
    lines.extend(
        [
            "",
            "## 6. Safety Recommendation Audit",
            "",
            f"- **Critical unsafe pattern flags (require manual review):** **{sf['critical_unsafe_flag_count']}**",
            f"- **Bin-color mentions without local-variation caveat:** {sf['universal_bin_color_warning_count']}",
        ]
    )
    if sf["critical_flags_sample"]:
        lines.append("")
        lines.append("| Row | Rule ID | Snippet |")
        lines.append("|---:|---|---|")
        for item in sf["critical_flags_sample"][:15]:
            safe_snip = item["snippet"].replace("|", "\\|")
            lines.append(f"| {item['row']} | `{item['rule_id']}` | {safe_snip} |")

    ov = report.get("train_eval_overlap")
    lines.extend(["", "## 7. Training vs. Independent Evaluation Overlap (Leakage Check)", ""])
    if ov:
        lines.extend(
            [
                f"- **Similarity threshold:** {ov['threshold']}",
                f"- **Exact overlaps:** **{ov['exact_overlap_count']}**",
                f"- **Near-duplicate overlaps:** **{ov['near_overlap_count']}**",
                f"- **Affected evaluation `test_id`s to replace:** `{ov['affected_eval_test_ids']}`",
            ]
        )
        if ov["near_overlaps"]:
            lines.append("")
            lines.append("| Eval ID | Train Row | Similarity | Eval Query | Train Instruction |")
            lines.append("|---|---:|---:|---|---|")
            for item in ov["near_overlaps"][:20]:
                eq = item["eval_query"].replace("|", "\\|")
                ti = item["train_instruction"].replace("|", "\\|")
                lines.append(
                    f"| `{item['eval_test_id']}` | {item['train_row']} | {item['similarity']} | {eq} | {ti} |"
                )
    else:
        lines.append("_Evaluation dataset not provided. Re-run with `--eval evaluation/test_dataset.csv` before benchmarking._")

    return "\n".join(lines) + "\n"


def validate_training_dataset(args: argparse.Namespace) -> int:
    train_path = Path(args.train)
    records, file_format = load_records(train_path)
    schema = inspect_schema(records, file_format)

    print("=" * 72)
    print("WasteWise AI — Adaption Training Dataset Inspector & Validator")
    print("=" * 72)
    print(f"File           : {train_path}")
    print(f"Format         : {file_format}")
    print(f"Total records  : {len(records)}")
    print("Discovered keys:", list(schema["discovered_keys"].keys()))
    if schema["nested_message_schemas"]:
        print("Nested message schemas:", schema["nested_message_schemas"])
    print("\nFirst row preview:")
    for k, v in schema["first_row_preview"].items():
        print(f"  {k}: {v}")

    if args.inspect_only:
        print("\n[--inspect-only] Schema inspection complete. No assumptions made.")
        return 0

    instructions, responses, extraction_meta = extract_instruction_response(
        records,
        instruction_col=args.instruction_col,
        response_col=args.response_col,
        input_col=args.input_col,
    )
    total = len(records)

    # Missing values across raw columns + extracted instruction/response
    per_col_missing = {}
    for k in schema["discovered_keys"].keys():
        missing_cnt = sum(
            1 for r in records if r.get(k) is None or (isinstance(r.get(k), str) and not r.get(k).strip())
        )
        per_col_missing[k] = missing_cnt

    empty_inst = sum(1 for x in instructions if not x.strip())
    empty_resp = sum(1 for x in responses if not x.strip())

    # Exact & near duplicates
    norm_inst = [normalize_text(x) for x in instructions]
    norm_pairs = [(normalize_text(i), normalize_text(r)) for i, r in zip(instructions, responses)]
    exact_dup_inst = len(norm_inst) - len(set(norm_inst))
    exact_dup_pairs = len(norm_pairs) - len(set(norm_pairs))
    near_dups = find_near_duplicates(instructions, threshold=args.near_dup_threshold)

    # Category & language distributions
    cat_counter: Counter = Counter()
    cat_method_counter: Counter = Counter()
    for resp in responses:
        cat, method = extract_category_from_response(resp)
        cat_counter[cat] += 1
        cat_method_counter[method] += 1

    lang_counter = Counter(detect_language(inst) for inst in instructions)

    # Response completeness
    char_lens = [len(r) for r in responses] or [0]
    word_lens = [len(r.split()) for r in responses] or [0]
    short_responses = [i for i, r in enumerate(responses) if len(r.strip()) < 80]

    # Output format compliance (12 WasteWise fields)
    per_field_counts: Dict[str, int] = {k: 0 for k in STRUCTURED_FIELD_PATTERNS}
    fields_per_row: List[int] = []
    for resp in responses:
        present = 0
        for field_name, pat in STRUCTURED_FIELD_PATTERNS.items():
            if re.search(pat, resp or ""):
                per_field_counts[field_name] += 1
                present += 1
        fields_per_row.append(present)

    full_compliance = sum(1 for c in fields_per_row if c == len(STRUCTURED_FIELD_PATTERNS))

    # Safety audit
    safety_audit = scan_unsafe_recommendations(responses)

    # Train/Eval overlap
    overlap_report = None
    if args.eval:
        eval_records, _ = load_records(Path(args.eval))
        overlap_report = find_train_eval_overlap(
            instructions, eval_records, threshold=args.overlap_threshold
        )

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "train_file": str(train_path),
        "schema": schema,
        "extraction": extraction_meta,
        "summary": {"total_examples": total},
        "missing_values": {
            "empty_instructions": empty_inst,
            "empty_responses": empty_resp,
            "per_column_missing": per_col_missing,
        },
        "duplicates": {
            "exact_duplicate_instructions": exact_dup_inst,
            "exact_duplicate_pairs": exact_dup_pairs,
            "near_dup_threshold": args.near_dup_threshold,
            "near_duplicate_pair_count": len(near_dups),
            "near_duplicate_pairs_sample": near_dups[:25],
        },
        "category_distribution": {
            "method_breakdown": dict(cat_method_counter),
            "counts": dict(cat_counter.most_common()),
        },
        "language_distribution": dict(lang_counter.most_common()),
        "response_completeness": {
            "char_min": int(min(char_lens)),
            "char_median": float(np.median(char_lens)),
            "char_mean": round(float(np.mean(char_lens)), 1),
            "char_max": int(max(char_lens)),
            "word_min": int(min(word_lens)),
            "word_median": float(np.median(word_lens)),
            "word_mean": round(float(np.mean(word_lens)), 1),
            "word_max": int(max(word_lens)),
            "short_responses_lt_80_chars": len(short_responses),
            "short_response_rows_sample": short_responses[:25],
        },
        "format_compliance": {
            "full_12_field_compliance_count": full_compliance,
            "full_12_field_compliance_pct": round(full_compliance / max(total, 1) * 100, 2),
            "avg_fields_present": round(float(np.mean(fields_per_row)) if fields_per_row else 0.0, 2),
            "per_field_coverage": {
                k: {"count": v, "pct": round(v / max(total, 1) * 100, 2)}
                for k, v in per_field_counts.items()
            },
        },
        "safety_audit": safety_audit,
        "train_eval_overlap": overlap_report,
    }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out = out_dir / "dataset_quality_report.json"
    md_out = out_dir / "dataset_quality_report.md"

    with json_out.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with md_out.open("w", encoding="utf-8") as f:
        f.write(render_markdown_report(report))

    print("\n--- Quality Summary ---")
    print(f"Empty instructions / responses : {empty_inst} / {empty_resp}")
    print(f"Exact duplicate instructions   : {exact_dup_inst}")
    print(f"Near-duplicate pairs (>={args.near_dup_threshold}) : {len(near_dups)}")
    print(
        f"12-field format compliance     : {full_compliance}/{total} "
        f"({report['format_compliance']['full_12_field_compliance_pct']}%)"
    )
    print(f"Critical unsafe flags          : {safety_audit['critical_unsafe_flag_count']}")
    print(f"Bin-color caveat warnings      : {safety_audit['universal_bin_color_warning_count']}")
    if overlap_report:
        print(
            f"Train/Eval overlaps            : {overlap_report['exact_overlap_count']} exact, "
            f"{overlap_report['near_overlap_count']} near-dup "
            f"(affected eval IDs: {overlap_report['affected_eval_test_ids']})"
        )
    print(f"\nReports written to:\n  - {json_out}\n  - {md_out}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="WasteWise AI — Dataset Schema Inspector & Quality Validator"
    )
    parser.add_argument("--train", type=str, help="Path to downloaded Adaption training dataset (.jsonl/.json/.csv/.parquet)")
    parser.add_argument("--eval", type=str, help="Path to independent evaluation dataset (.csv or .jsonl) for leakage check")
    parser.add_argument("--check-eval", type=str, help="Run Phase 1 integrity verification on the evaluation CSV dataset")
    parser.add_argument("--eval-jsonl", type=str, help="Optional evaluation JSONL path to verify CSV/JSONL parity")
    parser.add_argument("--inspect-only", action="store_true", help="Only discover and print schema without running full validation")
    parser.add_argument("--instruction-col", type=str, default=None, help="Explicit instruction column name override")
    parser.add_argument("--input-col", type=str, default=None, help="Optional secondary input column override")
    parser.add_argument("--response-col", type=str, default=None, help="Explicit response column name override")
    parser.add_argument("--near-dup-threshold", type=float, default=0.85, help="Cosine similarity threshold for near-duplicates (default: 0.85)")
    parser.add_argument("--overlap-threshold", type=float, default=0.75, help="Cosine similarity threshold for train/eval overlap (default: 0.75)")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory to save quality reports (default: results)")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.check_eval:
        return verify_eval_dataset(
            Path(args.check_eval),
            Path(args.eval_jsonl) if args.eval_jsonl else None,
        )

    if args.train:
        return validate_training_dataset(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
