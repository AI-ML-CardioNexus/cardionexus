"""Verify Kubernetes deployment and conversation recovery."""

import json
import subprocess
import time

import httpx

KUBECTL = [
    "kubectl",
    "--context",
    "kind-cardionexus",
    "-n",
    "cardionexus",
]


def backend_pods():

    output = subprocess.check_output(
        KUBECTL + [
            "get", "pods",
            "-l", "app=backend",
            "-o", "json",
        ],
        text=True,
    )

    return {
        pod["metadata"]["uid"]
        for pod in json.loads(output)["items"]
        if not pod["metadata"].get("deletionTimestamp")
    }


with httpx.Client(
    base_url="http://127.0.0.1:15174",
    timeout=120,
) as client:

    response = client.get("/api/health")
    response.raise_for_status()

    health = response.json()

    assert health["status"] == "ready"
    assert health["models_available"] == 16

    print("Backend health: PASS")

    response = client.get("/api/dataset")
    response.raise_for_status()

    dataset = response.json()

    assert dataset["heartbeats"] == 49686
    assert dataset["records"] == 22

    print("Dataset verification: PASS")

    response = client.post("/api/agent/conversations")
    response.raise_for_status()

    credentials = response.json()

    path = (
        "/api/agent/conversations/"
        + credentials["conversation_id"]
    )

    headers = {
        "X-Conversation-Token": credentials["access_token"],
    }

    try:

        start = time.perf_counter()

        response = client.post(
            path + "/chat",
            headers=headers,
            json={
                "question": (
                    "Compare CNN Stage 3 and "
                    "XGBoost Stage 3 by macro F1."
                ),
                "expected_next_position": 0,
            },
        )

        response.raise_for_status()

        result = response.json()

        assert "0.6155" in result["answer"]
        assert "0.5694" in result["answer"]
        assert result["next_position"] == 2

        print("MCP benchmark retrieval: PASS")

        print(
            f"Latency: {time.perf_counter() - start:.3f}s"
        )

        before = backend_pods()

        print("\nRestarting the Kubernetes backend...", flush=True)

        subprocess.run(
            KUBECTL + [
                "rollout", "restart", "deployment/backend",
            ],
            check=True,
        )

        subprocess.run(
            KUBECTL + [
                "rollout", "status",
                "deployment/backend",
                "--timeout=180s",
            ],
            check=True,
        )

        after = backend_pods()

        assert after - before

        print("Backend pod replacement: PASS")

        response = client.get(path, headers=headers)
        response.raise_for_status()

        assert len(response.json()["messages"]) == 2

        print("Conversation survived restart: PASS")

        response = client.post(
            path + "/chat",
            headers=headers,
            json={
                "question": "Which one has higher macro F1?",
                "expected_next_position": 2,
            },
        )

        response.raise_for_status()

        result = response.json()

        assert "0.6155" in result["answer"]
        assert result["next_position"] == 4

        print("Contextual conversation recovery: PASS")

    finally:

        client.delete(path, headers=headers)

print("\nKUBERNETES INTEGRATION TEST: PASS")
