import json
import secrets
import subprocess

command = [
    "kubectl",
    "--context",
    "kind-cardionexus",
    "-n",
    "cardionexus",
]

existing = subprocess.check_output(
    command + [
        "get", "secret", "cardionexus-db",
        "--ignore-not-found",
        "-o", "name",
    ],
    text=True,
).strip()

if existing:

    print("Existing database secret preserved.")

else:

    manifest = {
        "apiVersion": "v1",
        "kind": "Secret",
        "metadata": {
            "name": "cardionexus-db",
            "namespace": "cardionexus",
        },
        "type": "Opaque",
        "stringData": {
            "password": secrets.token_hex(32),
        },
    }

    subprocess.run(
        command + ["create", "-f", "-"],
        input=json.dumps(manifest),
        text=True,
        check=True,
    )
