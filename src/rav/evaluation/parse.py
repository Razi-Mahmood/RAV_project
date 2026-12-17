"""Parse the judge's JSON output into verified findings and omissions."""
from __future__ import annotations

import json
import re


def extract_json(text: str) -> dict:
    """Return the JSON object in the judge output.

    Tolerates ```json fences and text before or after the object, which models sometimes add
    despite the instruction not to.
    """
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in judge output.")
    return json.loads(text[start : end + 1])


def verified_findings(result: dict) -> list[str]:
    """Final finding list: candidate findings marked SUPPORTED, plus all omissions the judge added."""
    kept = [f["finding"] for f in result.get("candidate_findings", []) if f.get("verdict") == "SUPPORTED"]
    added = [o["finding"] for o in result.get("omissions", [])]
    return kept + added
