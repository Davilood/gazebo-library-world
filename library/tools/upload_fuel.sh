#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 David Martín Fortea
# SPDX-License-Identifier: Apache-2.0
# Uploads the library models to Gazebo Fuel (https://app.gazebosim.org).
#
#   export FUEL_TOKEN=<private token>     # app.gazebosim.org > Settings > Access tokens
#   tools/upload_fuel.sh                   # every library_* model, public, to your user
#   tools/upload_fuel.sh -o MyOrg          # to an organization
#   tools/upload_fuel.sh --dry-run         # only list what would be uploaded
#   tools/upload_fuel.sh library_chair_red library_bench   # only these models
#
# The models are uploaded as CC BY 4.0 (license in metadata.pbtxt): Fuel only accepts Creative Commons.
# Fuel refuses a model whose name already exists for that owner: upload a new version
# from the web app (model page > Edit) instead. The demo robot is not uploaded.
set -eo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="$HERE/models"
OWNER=""
DRY=0
NAMES=()
while [ $# -gt 0 ]; do
  case "$1" in
    -o|--owner) OWNER="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n 4,15p "$0"; exit 0 ;;
    *) NAMES+=("$1"); shift ;;
  esac
done
if [ ${#NAMES[@]} -eq 0 ]; then
  for d in "$MODELS"/library_*/; do
    n="$(basename "$d")"
    [ "$n" = "library_demo_robot" ] || NAMES+=("$n")
  done
fi
if [ "$DRY" = 0 ] && [ -z "$FUEL_TOKEN" ]; then
  echo "FUEL_TOKEN is not set (create a private token at https://app.gazebosim.org/settings)." >&2
  exit 1
fi
ok=0; fail=0
for n in "${NAMES[@]}"; do
  d="$MODELS/$n"
  for f in model.config model.sdf metadata.pbtxt thumbnails/1.png meshes/visual.glb; do
    [ -f "$d/$f" ] || { echo "$n: missing $f (run build_assets.py and generate_library.py first)" >&2; exit 1; }
  done
  if [ "$DRY" = 1 ]; then
    echo "would upload $n ($(du -sh "$d" | cut -f1))"
    continue
  fi
  args=(fuel upload -m "$d" --header "Private-Token: $FUEL_TOKEN")
  [ -n "$OWNER" ] && args+=(-o "$OWNER")
  if gz "${args[@]}"; then ok=$((ok + 1)); else echo "$n: upload failed" >&2; fail=$((fail + 1)); fi
done
[ "$DRY" = 1 ] || echo "uploaded $ok, failed $fail"
