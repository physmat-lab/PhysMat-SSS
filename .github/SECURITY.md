# Security Policy

## Supported Versions

Only the latest tagged release on the `main` branch of `PhysMat-SSS` receives security updates.

## Reporting a Vulnerability

If you discover a security vulnerability (for example, unsafe deserialization, path traversal, or memory exhaustion in the CLI or local web utility):

1. **Do not open a public GitHub issue** containing exploit code or proof-of-concept payloads.
2. Please use GitHub **Private Vulnerability Reporting** (under the repository `Security` tab -> `Report a vulnerability`), or send a plain-text report to the contact address listed in `COMMERCIAL_LICENSE.md`.
3. For maintainer workstation safety, **unsolicited binary attachments, macro-enabled office documents, compiled executables, or untrusted `.blend`/pickle files will not be opened**.

## Security Design Guarantees

- Model checkpoints are loaded strictly with `torch.load(..., weights_only=True)`.
- The local web utility (`demo_open_app.py`) binds exclusively to loopback `127.0.0.1` and enforces a `25 MB` upload limit.
- No network telemetry or automatic remote code execution is performed by `physmat`.
