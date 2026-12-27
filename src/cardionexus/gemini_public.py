"""Restrict Gemini inference to verified public research topics."""

import hashlib

from cardionexus.agent_followup import normalize_question

PUBLIC_QUESTIONS = {
    "what are the limitations of our research": "limitations",
    "what are the limitations of the study": "limitations",
    (
        "how were the ds1 cross-validation folds "
        "constructed in the original study"
    ): "cross_validation",
    (
        "how were confidence intervals estimated "
        "in our research article"
    ): "confidence_intervals",
}

PUBLIC_EVIDENCE = {
    "limitations": {
        "question": "What are the limitations of the study?",
        "summary": (
            "Each model configuration was trained once using "
            "a single seed. Bootstrap intervals capture "
            "evaluation-record variability, not training variability. "
            "Only 22 evaluation recordings were available, and "
            "minority classes were concentrated in few recordings. "
            "Stage comparisons were confounded by differences "
            "in hyperparameters, training duration and CNN capacity. "
            "No engineered-features-only baseline was evaluated. "
            "The evaluation was offline and annotation-assisted. "
            "Real-time and wearable performance were not established. "
            "Decision thresholds were not tuned."
        ),
        "hashes": {
            "knowledge-16-17": (
                "0b966e6f586da2f8fc837232f07b52dbd7431ef5d121c"
                "1783b556aa7b3e31dea"
            ),
            "knowledge-16-18": (
                "78da628a50b7571dca0a7824237c5be9dcc265bfe98de"
                "3b0c3b4dc9edee48715"
            ),
        },
    },
    "cross_validation": {
        "question": "How were the DS1 folds constructed?",
        "summary": (
            "Five record-grouped DS1 folds were generated "
            "using StratifiedGroupKFold with shuffling. "
            "Candidate assignments used seeds 0 to 999. "
            "Assignments missing a class in validation were rejected. "
            "Seed 186 produced the selected assignment by "
            "minimizing fold-size and class-proportion imbalance. "
            "The folds were reused for all models and stages. "
            "No classifier score was used for fold selection. "
            "No recording was split between training and validation. "
            "DS2 labels were not used for fitting or selection."
        ),
        "hashes": {
            "knowledge-5-9": (
                "bf3f0107fcf198c9457a5742a99620cee4a0013fcebe"
                "86ec03a5b19df76169d0"
            ),
        },
    },
    "confidence_intervals": {
        "question": "How were confidence intervals estimated?",
        "summary": (
            "A paired bootstrap over recordings was performed. "
            "The 22 DS2 recordings were resampled with replacement "
            "5,000 times. All beats within every sampled recording "
            "were included. Metrics were recomputed for all "
            "16 model-stage conditions using the same resamples. "
            "Percentile 95% intervals were calculated for macro F1 "
            "and paired differences between conditions. "
            "These intervals reflect between-patient variability "
            "in the evaluation set, not training variability."
        ),
        "hashes": {
            "knowledge-6-15": (
                "a19fbafa545ebaa01f8451d4b82b1bc38b174f57d81e"
                "9a9dc1ba652d0b424253"
            ),
            "knowledge-6-16": (
                "74e3ebc2964f20f0ec40dbd14d01ad8d767ff536538d"
                "146f6563f2572b20a184"
            ),
        },
    },
}


def resolve_public_topic(
    question: str,
    history: list | None = None,
) -> str | None:
    """Recognize only predefined standalone research questions."""

    if history:
        return None

    return PUBLIC_QUESTIONS.get(
        normalize_question(question)
    )


def select_public_passages(
    topic: str,
    records: list[dict],
) -> list[dict]:
    """Verify reviewed source fingerprints before inference."""

    if topic not in PUBLIC_EVIDENCE:
        raise ValueError("Unknown public research topic.")

    selected = []

    for record_id, expected_hash in (
        PUBLIC_EVIDENCE[topic]["hashes"].items()
    ):

        matches = [
            record for record in records
            if record.get("id") == record_id
        ]

        if len(matches) != 1:
            raise ValueError(
                f"Missing or duplicate public source: {record_id}"
            )

        record = matches[0]

        actual_hash = hashlib.sha256(
            record["text"].encode("utf-8")
        ).hexdigest()

        if actual_hash != expected_hash:
            raise ValueError(
                f"Public article source changed: {record_id}"
            )

        selected.append(record)

    return selected


def build_public_prompt(
    topic: str,
    records: list[dict],
) -> str:
    """Construct a prompt using only reviewed fixed content."""

    select_public_passages(topic, records)

    reviewed = PUBLIC_EVIDENCE[topic]

    return (
        "Answer using only the reviewed research evidence. "
        "Preserve numerical values and scientific terminology. "
        "Do not introduce unsupported claims. "
        "Answer in concise bullet points.\n\n"
        f"Question: {reviewed['question']}\n\n"
        f"Evidence: {reviewed['summary']}"
    )
