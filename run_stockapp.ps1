$secretsFile = Join-Path $PSScriptRoot ".streamlit\secrets.stockapp.toml"
& py -3.14 (Join-Path $PSScriptRoot "prepare_stockapp_auth.py")
if ($LASTEXITCODE -ne 0) {
    exit 1
}

& py -3.14 -m streamlit run stockapp.py --server.port 8502 --secrets.files $secretsFile
exit $LASTEXITCODE
