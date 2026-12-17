
import json
from pathlib import Path

source = Path("dataset/raw/wastewise_waste_sft.jsonl")
destination = Path("dataset/processed/wastewise_cleaned.jsonl")

with source.open("r", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

old_text = (
    "Use a vacuum or damp cloth for cleanup "
    "to avoid inhaling airborne particulates."
)

new_text = (
    "Avoid ordinary household vacuum cleaners and dry sweeping. "
    "Follow institutional safety procedures and use approved "
    "industrial collection equipment suitable for the specific "
    "metal dust and contamination involved."
)

corrected = 0

for row in rows:
    response = row["enhanced_completion"]

    if old_text in response:
        row["enhanced_completion"] = response.replace(
            old_text, new_text
        )
        corrected += 1

destination.parent.mkdir(parents=True, exist_ok=True)

with destination.open("w", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("=" * 55)
print("WasteWise AI - Dataset Cleaning")
print("=" * 55)
print(f"Original records : {len(rows)}")
print(f"Corrected records: {corrected}")
print(f"Final records    : {len(rows)}")
print(f"Saved to         : {destination}")
print("=" * 55)
