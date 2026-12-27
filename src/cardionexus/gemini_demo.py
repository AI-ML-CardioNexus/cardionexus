"""Data boundaries for public Gemini research mode."""

import hashlib
import json
import math
import os
from pathlib import Path

from cardionexus import rag_retrieval

PUBLIC_AGGREGATE_TOOLS = frozenset({
    "get_dataset_summary",
    "get_model_performance",
    "get_class_performance",
    "get_class_benchmark",
    "get_feature_stages",
    "get_model_benchmark",
})

MODELS = {
    "logistic", "random_forest", "xgboost", "cnn",
}

STAGES = {"S1", "S2", "S3", "S4"}

CLASSES = {"N", "S", "V", "F"}

METRICS = {
    "accuracy",
    "macro_f1",
    "balanced_accuracy",
    "weighted_f1",
    "macro_precision",
    "macro_recall",
    "mcc",
    "precision",
    "recall",
    "f1_score",
    "f1-score",
    "support",
}


def numeric_fields(data, fields):
    """Copy only approved finite numeric values."""

    return {
        key: value
        for key, value in data.items()
        if key in fields
        and type(value) in {int, float}
        and math.isfinite(value)
    }


def public_metric_row(data):
    """Retain only aggregate metrics and configuration labels."""

    output = numeric_fields(data, METRICS)

    if data.get("model") in MODELS:
        output["model"] = data["model"]

    if data.get("stage") in STAGES:
        output["stage"] = data["stage"]

    if data.get("heartbeat_class") in CLASSES:
        output["heartbeat_class"] = data["heartbeat_class"]

    return output


def project_public_tool_result(name, data):
    """Prevent unrestricted tool payloads reaching Gemini."""

    if name not in PUBLIC_AGGREGATE_TOOLS:
        raise ValueError("Tool is not approved for public inference.")

    if name == "get_dataset_summary":

        output = numeric_fields(
            data,
            {
                "heartbeats",
                "records",
                "waveform_length",
                "sampling_frequency",
            },
        )

        output["class_distribution"] = numeric_fields(
            data.get("class_distribution", {}),
            CLASSES,
        )

        output["dataset"] = "MIT-BIH Benchmark DS2"

        return output

    if name == "get_feature_stages":

        stages = []

        for item in data["stages"]:

            if item.get("stage") not in STAGES:
                continue

            stage = numeric_fields(
                item,
                {"waveform_samples", "auxiliary_features"},
            )

            stage["stage"] = item["stage"]
            stages.append(stage)

        return {"stages": stages}

    if name in {
        "get_model_benchmark",
        "get_class_benchmark",
    }:

        output = numeric_fields(
            data,
            {"configurations_evaluated", "best_score"},
        )

        if data.get("ranking_metric") in METRICS:
            output["ranking_metric"] = data["ranking_metric"]

        if data.get("heartbeat_class") in CLASSES:
            output["heartbeat_class"] = data["heartbeat_class"]

        output["results"] = [
            public_metric_row(item)
            for item in data.get("results", [])
        ]

        output["best_configurations"] = [
            public_metric_row(item)
            for item in data.get("best_configurations", [])
        ]

        return output

    output = public_metric_row(data)

    report = data.get("classification_report", {})

    if isinstance(report, dict) and report:
        output["classification_report"] = {
            label: numeric_fields(report[label], METRICS)
            for label in CLASSES
            if isinstance(report.get(label), dict)
        }

    return output


def prepare_public_article_context(data):
    """Allow only passages from an explicitly approved corpus."""

    expected_hash = os.getenv(
        "CARDIONEXUS_GEMINI_APPROVED_CORPUS_SHA256",
        "",
    )

    if not expected_hash:
        raise ValueError("Public article corpus is not approved.")

    path = Path(rag_retrieval.RAG_DIR) / "knowledge.jsonl"

    raw = path.read_bytes()

    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError("Approved article corpus has changed.")

    records = {}

    for line in raw.decode("utf-8").splitlines():

        record = json.loads(line)

        if record.get("document") != "cardionexus_article.pdf":
            raise ValueError("Unexpected article document.")

        if record["id"] in records:
            raise ValueError("Duplicate article passage.")

        records[record["id"]] = record

    if (
        data.get("source") != "research_article"
        or data.get("collection") != "knowledge"
    ):
        raise ValueError("Unapproved article collection.")

    selected = []

    for passage in data["passages"]:

        source = records.get(passage["id"])

        if source is None:
            raise ValueError("Unapproved article passage.")

        if any(
            source.get(field) != passage.get(field)
            for field in ("document", "section", "text")
        ):
            raise ValueError("Article passage verification failed.")

        selected.append({
            "section": source["section"],
            "text": source["text"],
        })

    if not selected:
        raise ValueError("No approved article evidence.")

    return {"passages": selected}
