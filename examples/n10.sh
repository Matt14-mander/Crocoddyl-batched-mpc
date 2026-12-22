#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/n9.sh" --free-contact "$@"
