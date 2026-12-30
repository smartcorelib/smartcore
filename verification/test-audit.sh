#!/usr/bin/env bash
# Run from verification/ with `lake env bash test-audit.sh` after lake build.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
project_path=$LEAN_PATH
export LEAN_PATH="$tmp:$project_path"
cat > "$tmp/Probe.lean" <<'EOF'
module
public axiom probeAssumption : False
private theorem indirect : False := probeAssumption
public theorem Smartcore.probe : False := indirect
EOF
(cd "$tmp" && lean -o Probe.olean Probe.lean)

expect_failure() {
  if lean --stdin > "$tmp/result" 2>&1; then
    echo "Audit accepted invalid input: $1" >&2
    exit 1
  fi
  grep -Fq "$1" "$tmp/result" || { cat "$tmp/result" >&2; exit 1; }
}

sed '/^import Lean$/a\
import Probe
' Audit.lean | expect_failure 'Unexpected axiom probeAssumption in Smartcore.probe'
sed '/^import Smartcore$/d' Audit.lean | expect_failure 'No Smartcore theorems audited'

# Check source modules even when the theorem name has no Smartcore prefix.
mkdir -p "$tmp/Smartcore"
for visibility in public private; do
  cat > "$tmp/Smartcore/Probe.lean" <<EOF
module
public axiom sourceAssumption : False
$visibility theorem Outside.probe : False := sourceAssumption
EOF
  (cd "$tmp" && lean -o Smartcore/Probe.olean Smartcore/Probe.lean)
  sed 's/^import Smartcore$/import Smartcore.Probe/' Audit.lean |
    expect_failure 'Unexpected axiom sourceAssumption in'
done

# Discover files independently of the import list so a missing import fails CI.
# The temporary Smartcore directory shadows the project's compiled modules.
LEAN_PATH="$project_path" lean Audit.lean > "$tmp/report" || {
  cat "$tmp/report" >&2
  exit 1
}
cat "$tmp/report"
for file in Smartcore/*.lean; do
  name=${file##*/}
  grep -Fq "Audited Smartcore.${name%.lean}:" "$tmp/report" || {
    echo "No theorem audited in $file" >&2
    exit 1
  }
done
