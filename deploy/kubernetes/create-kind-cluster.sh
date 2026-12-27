#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

for directory in data models results; do
    test -d "${ROOT}/${directory}"
done

kind create cluster \
    --name cardionexus \
    --wait 120s \
    --config - <<YAML
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
  - role: control-plane
    extraMounts:
      - hostPath: "${ROOT}/data"
        containerPath: /cardionexus/data
        readOnly: true

      - hostPath: "${ROOT}/models"
        containerPath: /cardionexus/models
        readOnly: true

      - hostPath: "${ROOT}/results"
        containerPath: /cardionexus/results
        readOnly: true
YAML
