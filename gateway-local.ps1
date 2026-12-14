$ErrorActionPreference='Continue'
Push-Location $PSScriptRoot
try {
  & docker compose --env-file .env --env-file .env.local -f compose.yaml @args
  $rc=$LASTEXITCODE
} finally {Pop-Location}
exit $rc
