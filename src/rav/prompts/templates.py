"""Judge prompts.

Two variants:
- "simple" (default): the project's current system prompt. Image + candidate report only; the
  system prompt carries the task, error types and JSON schema, and the user turn is just the report.
- "paper": the chain-of-thought prompts from paper Appendix B.
    COT1: image + candidate report (no retrieval).
    COT2: image + candidate report + K retrieved reports from visually similar studies.
"""
from __future__ import annotations

from typing import Sequence

PROMPT_VARIANTS = ("simple", "paper")

SIMPLE_SYSTEM_PROMPT = """\
You are a board-certified radiologist evaluating an automatically generated chest X-ray report. You are given two  inputs:
1. A frontal chest X-ray image (when available).
2. A candidate report produced by an automated system. This report may contain one or more errors of the following types:
• HALLUCINATION: a finding stated in the report that is not present in the image.
• OMISSION: a finding present in the image that is not stated in the report.
• LOCATION_ERROR: a finding correctly identified but assigned to the wrong
anatomical location.
• SEVERITY_ERROR: a finding correctly identified but with incorrect severity,
size, or extent.
• NEGATION_ERROR: a finding incorrectly affirmed or denied.

Your task is to determine whether the report accurately describes the image, identify any errors, and identify any clinically important findings the report has omitted. Reason in phases if you want. Output your reasoning as a single JSON object matching the schema below. Do not include any text outside the JSON object.
{
"image_findings": [
{"finding": "string", "location": "string",
"severity": "string or null", "confidence": 0.0}
],
"candidate_findings": [
{"finding": "string", "entity": "string",
"location": "string", "severity": "string or null",
"presence": "affirmed | denied",
"verdict": "SUPPORTED | HALLUCINATION | LOCATION_ERROR
| SEVERITY_ERROR | NEGATION_ERROR | UNCERTAIN",
"evidence": "string", "confidence": 0.0}
],
"omissions": [
{"finding": "string",
"source": "image | retrieval | both",
"severity": "minor | major",
"confidence": 0.0}
],
"overall": {
"verdict": "CORRECT | PARTIALLY_CORRECT | INCORRECT",
"confidence": 0.0,
"summary": "string"
}
}"""


def simple_user_message(candidate_report: str) -> str:
    """User turn for the simple prompt: the candidate report only."""
    return f"[CANDIDATE REPORT]\n{candidate_report.strip()}"

SYSTEM_MESSAGE = """\
You are a board-certified radiologist evaluating an automatically generated chest X-ray report. \
Your task is to determine whether the report accurately describes the image, identify any errors, \
and identify any clinically important findings the report has omitted.

You may be given up to three inputs:
1. A frontal chest X-ray image (when available).
2. A candidate report produced by an automated system. This report may contain one or more errors \
of the following types:
   - HALLUCINATION: a finding stated in the report that is not present in the image.
   - OMISSION: a finding present in the image that is not stated in the report.
   - LOCATION_ERROR: a finding correctly identified but assigned to the wrong anatomical location.
   - SEVERITY_ERROR: a finding correctly identified but with incorrect severity, size, or extent.
   - NEGATION_ERROR: a finding incorrectly affirmed or denied.
3. A set of K actual reports written by radiologists for chest X-ray images that are visually \
similar to the input image (when available). These reports belong to other patients and should be \
treated as evidence about what findings are commonly present in images of this visual class, not as \
ground truth for the input image.

Reason in phases. Complete each phase before beginning the next. Do not revise an earlier phase \
after seeing later inputs. Output your reasoning as a single JSON object matching the schema below. \
Do not include any text outside the JSON object."""

OUTPUT_SCHEMA = """\
{
  "image_findings": [
    {"finding": "string", "location": "string",
     "severity": "string or null", "confidence": 0.0}
  ],
  "retrieval_consensus": [
    {"finding": "string", "support_count": 0,
     "confirmed_in_image": true}
  ],
  "candidate_findings": [
    {"finding": "string", "entity": "string",
     "location": "string", "severity": "string or null",
     "presence": "affirmed | denied",
     "verdict": "SUPPORTED | HALLUCINATION | LOCATION_ERROR | SEVERITY_ERROR | NEGATION_ERROR | UNCERTAIN",
     "evidence": "string", "confidence": 0.0}
  ],
  "omissions": [
    {"finding": "string",
     "source": "image | retrieval | both",
     "severity": "minor | major",
     "confidence": 0.0}
  ],
  "overall": {
    "verdict": "CORRECT | PARTIALLY_CORRECT | INCORRECT",
    "confidence": 0.0,
    "summary": "string"
  }
}"""

PHASE_1 = """\
Phase 1: Independent image analysis.
Examine the chest X-ray. Without referring to the candidate report, list the radiological findings \
you observe. For each finding, record (a) the finding description, (b) the anatomical location, \
(c) the severity or extent if applicable, (d) presence or absence, and (e) your confidence on a scale \
of 0.0 to 1.0. Include only findings you can directly observe in the image. Record this as the field \
image_findings."""

PHASE_2 = """\
Phase 2: Retrieval consensus.
Read the K retrieved reports. Identify findings that appear across retrieved reports, and identify \
the consensus expectation for images of this visual class. For each consensus finding, record \
(a) the finding description, (b) the number of retrieved reports that mention it, and (c) whether your \
independent analysis confirms this finding. Record this as the field retrieval_consensus."""

PHASE_3_COT1 = """\
Phase 3: Per-finding verification of the candidate report.
Decompose the candidate report into atomic findings of the form (entity, location, severity, presence). \
For each atomic finding, determine whether it is supported by Phase 1. Assign a verdict from \
{SUPPORTED, HALLUCINATION, LOCATION_ERROR, SEVERITY_ERROR, NEGATION_ERROR, UNCERTAIN}. For each finding, \
record the verdict, a short evidence string citing Phase 1 (or "candidate-only" if Phase 1 does not \
contain corroborating evidence), and a confidence value between 0.0 and 1.0. Record this as the field \
candidate_findings."""

PHASE_3_COT2 = """\
Phase 3: Per-finding verification of the candidate report.
Decompose the candidate report into atomic findings of the form (entity, location, severity, presence). \
For each atomic finding, determine whether it is supported by Phase 1 and consistent with Phase 2. \
Assign a verdict from {SUPPORTED, HALLUCINATION, LOCATION_ERROR, SEVERITY_ERROR, NEGATION_ERROR, \
UNCERTAIN}. For each finding, record the verdict, a short evidence string citing Phase 1 or Phase 2, \
and a confidence value between 0.0 and 1.0. Record this as the field candidate_findings."""

PHASE_4_COT1 = """\
Phase 4: Omission detection.
For each finding in Phase 1 that is not represented in the candidate report, record an omission with \
(a) the finding description, (b) the provenance source (image), (c) clinical severity (minor, major), \
and (d) confidence between 0.0 and 1.0. Major severity is reserved for findings that would change \
clinical management. Record this as the field omissions."""

PHASE_4_COT2 = """\
Phase 4: Omission detection.
For each finding in Phase 1 or Phase 2 that is not represented in the candidate report, record an \
omission with (a) the finding description, (b) the provenance source (image, retrieval, or both), \
(c) clinical severity (minor, major), and (d) confidence between 0.0 and 1.0. Major severity is reserved \
for findings that would change clinical management. Record this as the field omissions."""

PHASE_5 = """\
Phase 5: Aggregated verdict.
Produce an overall correctness label from {CORRECT, PARTIALLY_CORRECT, INCORRECT} and an overall \
confidence value between 0.0 and 1.0. CORRECT requires no HALLUCINATION, LOCATION_ERROR, \
SEVERITY_ERROR, or NEGATION_ERROR verdicts in Phase 3, and no major-severity omissions in Phase 4. \
INCORRECT applies when at least one major-severity error or omission is present. PARTIALLY_CORRECT \
applies otherwise. Record this as the field overall."""


def system_message() -> str:
    """System message shared by COT1 and COT2, followed by the output schema."""
    return f"{SYSTEM_MESSAGE}\n\nOutput schema:\n{OUTPUT_SCHEMA}"


def cot1_user_message(candidate_report: str) -> str:
    """COT1 (no retrieval). Phase 2 is omitted, as in the paper; retrieval_consensus is returned empty."""
    phases = "\n\n".join([PHASE_1, PHASE_3_COT1, PHASE_4_COT1, PHASE_5])
    return (
        f"[CANDIDATE REPORT]\n{candidate_report.strip()}\n\n"
        f"[REASONING PHASES]\n{phases}"
    )


def cot2_user_message(candidate_report: str, retrieved_reports: Sequence[str]) -> str:
    """COT2 (full retrieval). retrieved_reports must be ordered most similar first."""
    if not retrieved_reports:
        raise ValueError("COT2 needs at least one retrieved report; use cot1_user_message instead.")
    numbered = "\n".join(f"({i}) {r.strip()}" for i, r in enumerate(retrieved_reports, start=1))
    phases = "\n\n".join([PHASE_1, PHASE_2, PHASE_3_COT2, PHASE_4_COT2, PHASE_5])
    return (
        f"[CANDIDATE REPORT]\n{candidate_report.strip()}\n\n"
        "[RETRIEVED REPORTS]\n"
        "The following reports describe visually similar chest X-ray studies from different patients, "
        "ordered by visual similarity (most similar first).\n"
        f"{numbered}\n\n"
        f"[REASONING PHASES]\n{phases}"
    )


def build_messages(
    candidate_report: str,
    retrieved_reports: Sequence[str] | None = None,
    variant: str = "simple",
) -> list[dict]:
    """Chat messages for the judge.

    variant="simple": the project's system prompt; image + candidate report only.
    variant="paper": Appendix B; COT2 when retrieved reports are given, else COT1.
    """
    if variant not in PROMPT_VARIANTS:
        raise ValueError(f"Unknown prompt variant {variant!r}; choose from {PROMPT_VARIANTS}.")
    if variant == "simple":
        if retrieved_reports:
            raise ValueError(
                "The simple prompt takes no retrieved reports. Clear them, or use variant='paper' for COT2."
            )
        return [
            {"role": "system", "content": SIMPLE_SYSTEM_PROMPT},
            {"role": "user", "content": simple_user_message(candidate_report)},
        ]
    user = (
        cot2_user_message(candidate_report, retrieved_reports)
        if retrieved_reports
        else cot1_user_message(candidate_report)
    )
    return [
        {"role": "system", "content": system_message()},
        {"role": "user", "content": user},
    ]
