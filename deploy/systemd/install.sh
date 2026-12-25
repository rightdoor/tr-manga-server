#!/usr/bin/env bash
# Render the systemd unit template for Linux deployment without personal paths.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONFIG_PATH="${1:-${PROJECT_DIR}/config.yaml}"
if [[ "${CONFIG_PATH}" != /* ]]; then
  CONFIG_PATH="${PROJECT_DIR}/${CONFIG_PATH}"
fi
if [ -n "${MANGA_SERVER_PYTHON:-}" ]; then
  PYTHON_BIN="${MANGA_SERVER_PYTHON}"
elif [ -x "${PROJECT_DIR}/.venv/bin/python" ]; then
  PYTHON_BIN="${PROJECT_DIR}/.venv/bin/python"
elif [ -x "${PROJECT_DIR}/venv/bin/python" ]; then
  PYTHON_BIN="${PROJECT_DIR}/venv/bin/python"
elif [ -x "${HOME}/opt/venv-ml/bin/python" ]; then
  PYTHON_BIN="${HOME}/opt/venv-ml/bin/python"
else
  PYTHON_BIN="$(command -v python3)"
fi
PYTHON_BIN="${PYTHON_BIN:-python3}"
UNIT_DIR="${XDG_CONFIG_HOME:-${HOME}/.config}/systemd/user"
mkdir -p "${UNIT_DIR}"
TEMPLATE="${SCRIPT_DIR}/manga-server.service"
if [ ! -f "${TEMPLATE}" ]; then
  echo "template not found: ${TEMPLATE}" >&2
  exit 1
fi
escape_sed() {
  printf '%s' "$1" | sed -e 's/[|\\]/\\&/g'
}
PROJECT_ESC="$(escape_sed "${PROJECT_DIR}")"
PYTHON_ESC="$(escape_sed "${PYTHON_BIN}")"
CONFIG_ESC="$(escape_sed "${CONFIG_PATH}")"
sed \
  -e "s|@PROJECT_DIR@|${PROJECT_ESC}|g" \
  -e "s|@PYTHON_BIN@|${PYTHON_ESC}|g" \
  -e "s|@CONFIG_PATH@|${CONFIG_ESC}|g" \
  "${TEMPLATE}" > "${UNIT_DIR}/manga-server.service"
echo "installed ${UNIT_DIR}/manga-server.service"
echo "ExecStart: ${PYTHON_BIN} ${PROJECT_DIR}/manga-server serve --config ${CONFIG_PATH}"
echo "run: systemctl --user daemon-reload && systemctl --user enable --now manga-server"
echo "logs: journalctl --user -u manga-server -f"
if grep -q "@" "${UNIT_DIR}/manga-server.service"; then
  echo "WARNING: placeholder @ remains in rendered unit" >&2
  exit 1
fi
