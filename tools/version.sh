#!/usr/bin/env bash
# version.sh — shared piper-lcars versioning (YY.MMDD.##).
#
#   tools/version.sh                prints release version, e.g. 26.1221.01
#   tools/version.sh --cargo        prints Cargo-compatible semver (no leading zeros)
#   tools/version.sh --android-code prints monotonic Android versionCode (YYMMDDNN)
set -euo pipefail
cd "$(dirname "$0")/.."

YY=$(date -u +%y)
MMDD=$(date -u +%m%d)
PREFIX="${YY}.${MMDD}"

HEAD_TAG=$( { git tag --points-at HEAD 2>/dev/null || true; } | grep -E "^${PREFIX}\.[0-9]{2}$" | sort -V | tail -n 1 || true)
if [ -n "$HEAD_TAG" ]; then
  VERSION="$HEAD_TAG"
else
  LAST=$( { git tag -l "${PREFIX}.*" 2>/dev/null || true; } | grep -E "^${PREFIX}\.[0-9]{2}$" | sort -V | tail -n 1 || true)
  if [ -z "$LAST" ]; then
    SEQ="01"
  else
    NUM=$(echo "$LAST" | awk -F. '{print $3}')
    SEQ=$(printf "%02d" $((10#$NUM + 1)))
  fi
  VERSION="${PREFIX}.${SEQ}"
fi

SEQ="${VERSION##*.}"
case "${1:-}" in
  --cargo)
    MM=$(date -u +%m)
    DD=$(date -u +%d)
    MAJOR=$(( (10#$YY - 20) * 12 + 10#$MM ))
    MINOR=$((10#$DD))
    PATCH=$((10#$SEQ))
    echo "${MAJOR}.${MINOR}.${PATCH}"
    ;;
  --android-code)
    echo "$((10#${YY}${MMDD}${SEQ}))"
    ;;
  *)
    echo "$VERSION"
    ;;
esac
