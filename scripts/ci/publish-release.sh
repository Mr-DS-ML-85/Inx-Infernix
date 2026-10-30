#!/usr/bin/env bash
# Create (or reuse) the Gitea release for $TAG and upload dist/release/*.
# Notes come from docs/releases/$TAG.md, else the tag's annotation.
# Env: TAG, GITEA_URL (e.g. https://git.furylogic.com), REPO (owner/name),
#      TOKEN (needs write access to releases). DRY_RUN=1: read only, print
#      what would be created / uploaded.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${TAG:?}" "${GITEA_URL:?}" "${REPO:?}" "${TOKEN:?}"

API="$GITEA_URL/api/v1/repos/$REPO"
auth=(-H "Authorization: token $TOKEN")

if [ -f "docs/releases/$TAG.md" ]; then body=$(cat "docs/releases/$TAG.md")
else body=$(git tag -l --format='%(contents)' "$TAG"); fi

id=$(curl -sf "${auth[@]}" "$API/releases/tags/$TAG" | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])' 2>/dev/null || true)
if [ -z "$id" ] && [ -n "${DRY_RUN:-}" ]; then echo "would create release $TAG"; exit 0; fi
if [ -z "$id" ]; then
  payload=$(TAG="$TAG" BODY="$body" python3 -c 'import os,json; print(json.dumps({"tag_name": os.environ["TAG"], "name": "inx " + os.environ["TAG"], "body": os.environ["BODY"]}))')
  id=$(curl -sf "${auth[@]}" -H "Content-Type: application/json" -d "$payload" "$API/releases" \
       | python3 -c 'import sys,json; print(json.load(sys.stdin)["id"])')
fi
echo "release $TAG: id $id"

# Replace assets of the same name (re-running the job must not fail).
existing=$(curl -sf "${auth[@]}" "$API/releases/$id/assets")
for f in dist/release/*; do
  name=$(basename "$f")
  old=$(NAME="$name" python3 -c 'import os,sys,json; print(next((a["id"] for a in json.load(sys.stdin) if a["name"] == os.environ["NAME"]), ""))' <<<"$existing")
  if [ -n "${DRY_RUN:-}" ]; then echo "  would upload $name${old:+ (replacing asset $old)}"; continue; fi
  [ -n "$old" ] && curl -sf -X DELETE "${auth[@]}" "$API/releases/$id/assets/$old" >/dev/null
  curl -sf "${auth[@]}" -F "attachment=@$f" "$API/releases/$id/assets?name=$name" >/dev/null
  echo "  uploaded $name"
done
