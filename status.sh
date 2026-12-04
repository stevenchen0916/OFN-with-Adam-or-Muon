#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ ! -s logs/submitted.tsv ]]; then echo 'No jobs recorded in this directory'; exit 0; fi
if [[ $# -gt 0 ]]; then
  row=$(awk -v job="$1" '$1==job {line=$0} END {print line}' logs/submitted.tsv)
else
  row=$(tail -n 1 logs/submitted.tsv)
fi
[[ -n "$row" ]] || { echo 'Unknown local job ID'; exit 2; }
read -r id name <<< "$row"
sacct -j "$id" --format=JobID,State,ExitCode,Elapsed || true
log="$PWD/logs/$name-$id.log"
echo "$log"
if [[ -f "$log" ]]; then tail -n 50 "$log"; else squeue -j "$id" || true; fi
