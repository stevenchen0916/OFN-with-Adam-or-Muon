probe_python() {
  [[ -x "$1" ]] && "$1" -c 'import torch, deepxde, scipy, numpy, psutil, tqdm; assert hasattr(torch.optim, "Muon")' >/dev/null 2>&1
}
choose_python() {
  local exe
  if [[ -n "${REV_PY:-}" ]]; then
    if probe_python "$REV_PY"; then echo "$REV_PY"; return; fi
    echo "REV_PY does not supply the required training stack: $REV_PY" >&2; return 1
  fi
  for exe in "$HOME/HeatProject/.venv/bin/python" "$PWD/.venv/bin/python" "${VIRTUAL_ENV:-/nonexistent}/bin/python" "${CONDA_PREFIX:-/nonexistent}/bin/python" "$(command -v python3 || true)"; do
    if probe_python "$exe"; then echo "$exe"; return; fi
  done
  while IFS= read -r exe; do
    if probe_python "$exe"; then echo "$exe"; return; fi
  done < <(find "$HOME" -maxdepth 7 -path '*/bin/python' -print 2>/dev/null)
  echo "No compatible Python found. Activate the original environment or export REV_PY=/absolute/path/to/python and resubmit this single job." >&2
  return 1
}
