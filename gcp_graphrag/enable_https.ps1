# enable_https.ps1
# Generates a self-signed SSL certificate for localhost
# This allows browser microphone API to work on localhost
# Run ONCE from inside gcp_graphrag/ directory

Write-Host "Setting up HTTPS for localhost..." -ForegroundColor Cyan
Write-Host ""

# Check if mkcert is available
$mkcert = Get-Command mkcert -ErrorAction SilentlyContinue

if ($mkcert) {
    Write-Host "Using mkcert (trusted certificate)..." -ForegroundColor Green
    mkcert -install
    mkcert -key-file localhost-key.pem -cert-file localhost-cert.pem localhost 127.0.0.1
} else {
    Write-Host "mkcert not found. Using Python to generate self-signed cert..." -ForegroundColor Yellow
    Write-Host "(Browser will show security warning — click Advanced -> Proceed)" -ForegroundColor Yellow
    Write-Host ""
    python -c "
try:
    from cryptography import x509
    from cryptography.x509.oid import NameOID
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509 import DNSName, IPAddress
    import ipaddress, datetime

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, 'localhost'),
    ])
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.utcnow())
        .not_valid_after(datetime.datetime.utcnow() + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName([
            DNSName('localhost'),
            IPAddress(ipaddress.IPv4Address('127.0.0.1')),
        ]), critical=False)
        .sign(key, hashes.SHA256())
    )
    with open('localhost-key.pem', 'wb') as f:
        f.write(key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption()
        ))
    with open('localhost-cert.pem', 'wb') as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))
    print('Certificates generated: localhost-cert.pem, localhost-key.pem')
except ImportError:
    print('ERROR: pip install cryptography')
"
}

Write-Host ""

if (Test-Path "localhost-cert.pem") {
    Write-Host "SSL certificates created!" -ForegroundColor Green
    Write-Host ""
    Write-Host "Now update start_server.ps1 — change the last line from:" -ForegroundColor Yellow
    Write-Host "  python -m uvicorn server:app --reload --port 8000"
    Write-Host ""
    Write-Host "To:" -ForegroundColor Yellow
    Write-Host "  python -m uvicorn server:app --reload --port 8000 --ssl-keyfile localhost-key.pem --ssl-certfile localhost-cert.pem"
    Write-Host ""
    Write-Host "And update the UI .env:" -ForegroundColor Yellow
    Write-Host "  echo REACT_APP_API_URL=https://localhost:8000 > ..\gcp_graphrag_ui\.env.local"
    Write-Host "  echo HTTPS=true >> ..\gcp_graphrag_ui\.env.local"
    Write-Host ""
    Write-Host "Then restart both server and UI. Microphone will work!" -ForegroundColor Green
} else {
    Write-Host "Certificate generation failed." -ForegroundColor Red
}
