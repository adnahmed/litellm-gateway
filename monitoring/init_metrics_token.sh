#!/bin/sh
# Populate a private token volume from the gateway environment or standalone file.
set -eu
LC_ALL=C
export LC_ALL
src="${METRICS_TOKEN_SOURCE:-/source/litellm_metrics_token}"
dst="${METRICS_TOKEN_DESTINATION:-/token/litellm_metrics_token}"
fail() { printf '%s\n' "$1" >&2; exit 1; }
# Unified Compose uses environment mode; the legacy host path is never touched.
# File mode remains available for the standalone monitoring stack.
case "${METRICS_TOKEN_MODE:-file}" in
  environment)
    if [ "${LITELLM_METRICS_TOKEN+x}" = x ]; then
      token=$LITELLM_METRICS_TOKEN
    else
      token=${LITELLM_MASTER_KEY:-}
    fi
    [ -n "$token" ] || fail "Set LITELLM_MASTER_KEY (or a valid dedicated LITELLM_METRICS_TOKEN) in the gateway env_file. No host monitoring token file is required."
    ;;
  file)
    [ ! -L "$src" ] || fail "Monitoring token must not be a symlink."
    [ ! -d "$src" ] || fail "Standalone monitoring token is a directory; use --repair-monitoring-token to repair ONLY an empty directory."
    [ -f "$src" ] && [ -s "$src" ] || fail "Standalone monitoring token missing/empty; use --prepare-monitoring-token."
    token=$(cat "$src")
    ;;
  *) fail "Unknown METRICS_TOKEN_MODE (expected environment or file).";;
esac
case "$token" in \"*|\'*) fail "Token must not contain wrapping quotes.";; esac
case "$token" in ''|*[![:graph:]]*|Bearer*|sk-change*|*'${'*|os.environ/*) fail "Invalid monitoring token format; expected the raw key only.";; esac
[ ! -L "$dst" ] && [ ! -d "$dst" ] || fail "Destination token path is not a regular file; inspect the token volume."
umask 077
tmp=$(mktemp "${dst}.tmp.XXXXXX")
trap 'rm -f "$tmp"' EXIT HUP INT TERM
printf '%s\n' "$token" > "$tmp"
# Only this dedicated volume copy is made readable by Prometheus; host files are untouched.
chmod 0444 "$tmp"
mv -f "$tmp" "$dst"
printf '%s\n' "Monitoring token copied into the private Prometheus volume."
