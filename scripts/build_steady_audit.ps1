$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$srcWin = Join-Path $repoRoot "native\steadyBudgetAudit"
$drive = $srcWin.Substring(0, 1).ToLower()
$rest = $srcWin.Substring(2).Replace("\", "/")
$srcWsl = "/mnt/$drive$rest"

$cmd = 'source /opt/openfoam10/etc/bashrc >/dev/null 2>&1 || true; set -e; export FOAM_AUDIT_BIN="$FOAM_USER_APPBIN"; mkdir -p "$FOAM_AUDIT_BIN"; rm -rf /tmp/steadyBudgetAudit_build; cp -r "' + $srcWsl + '" /tmp/steadyBudgetAudit_build; cd /tmp/steadyBudgetAudit_build; wmake; ls -la "$FOAM_USER_APPBIN/steadyBudgetAudit"'
wsl.exe -d Ubuntu -- bash -lc $cmd
