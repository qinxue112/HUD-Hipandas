#!/usr/bin/env bash
set -euo pipefail
package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${HIPANDAS_PYTHON:-python}"
if [[ -z "${VIRTUAL_ENV:-}" && -x "$package_dir/../.venv/bin/python" ]]; then
  python_bin="$package_dir/../.venv/bin/python"
fi
exec "$python_bin" -u "$package_dir/main.py" "$@"
