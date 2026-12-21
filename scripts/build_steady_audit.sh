#!/usr/bin/env bash
set -euo pipefail

# Build read-only OpenFOAM 10 steady three-conservation auditor (steadyBudgetAudit)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/../native/steadyBudgetAudit"

if [ -f /opt/openfoam10/etc/bashrc ]; then
  # shellcheck disable=SC1091
  source /opt/openfoam10/etc/bashrc
fi

mkdir -p "${FOAM_USER_APPBIN}"
BUILD_DIR="$(mktemp -d /tmp/steadyBudgetAudit_build.XXXXXX)"
trap 'rm -rf "${BUILD_DIR}"' EXIT

cp -r "${SRC_DIR}/." "${BUILD_DIR}/"
cd "${BUILD_DIR}"
wmake
ls -la "${FOAM_USER_APPBIN}/steadyBudgetAudit"
