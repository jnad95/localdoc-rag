"""Deterministic seed documents for RAG simulation runs.

Generates a mix of .md, .txt, .docx and multi-page .pdf files into a target
directory. All content is authored here so simulations are reproducible and
no binary fixtures need to be committed to git.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable


HR_POLICY_MD = """# Northstar HR Handbook - 2026

## Paid Parental Leave

Full-time employees with at least 6 months of tenure receive 12 weeks of paid
parental leave. Contractors, interns, and part-time employees are NOT eligible
for paid parental leave and receive 0 weeks.

California-based full-time employees receive 16 weeks of paid parental leave
instead of the standard 12 weeks. The 12-week figure does not apply to
California employees. Employees in Oregon are covered by a pilot program that
provides 10 weeks of paid parental leave through December 31, 2026.

Employees must submit a parental leave request at least 30 days before the
start date. The 30-day notice requirement is waived for medical emergencies.

## Vacation and Sick Leave

Full-time employees accrue 20 vacation days per year and 10 paid sick days per
year. Vacation days do not roll over into the next calendar year, while unused
sick days roll over with a cap of 40 days.

## Remote Work Stipend

Full-time employees receive a one-time $750 home office stipend. Contractors
receive no stipend. All stipend requests must be approved by the employee's
manager before purchase.

## Benefits Enrollment

Open enrollment runs from November 1 to November 21 each year. New hires have
30 days from their start date to enroll in health coverage.
"""

INCIDENT_RUNBOOK_TXT = """Atlas Platform Incident Runbook (Revision 4.1)

## Severity Definitions

SEV-1: Complete service outage or confirmed data loss. The on-call engineer
must acknowledge the page within 10 minutes, declare an incident commander,
and notify the VP of Engineering within 30 minutes.

SEV-2: Major feature degradation affecting more than 5% of active tenants.
The on-call engineer must acknowledge within 30 minutes and notify the service
owner within 2 hours.

SEV-3: Minor defect with a workaround available. Acknowledge within 4 hours
and file a tracking ticket. No pager notification is required.

## Special Rules

Any suspected database corruption is ALWAYS classified as SEV-1 regardless of
the number of affected tenants or customer impact.

During the annual release freeze from December 20 through January 5, SEV-2
alerts also require notifying the release manager.

## Infrastructure

The primary telemetry storage cluster is ATLAS-WEST-2. Automated snapshots run
daily at 04:15 UTC and are retained for 45 days. The secondary archive cluster
is ATLAS-EAST-9 and retains snapshots for 30 days.

The incident bridge channel is #atlas-incidents and the status page is
status.atlas-platform.example.
"""

VENDOR_CONTRACT_DOCX = """# Master Services Agreement - Meridian Data Corp

## Effective Date

This agreement is effective March 1, 2026 and governs all deliverables listed
in Exhibit A.

## Exhibit A: Deliverables and Late Penalties

Milestone | Due Date | Late Penalty (USD)
Phase 1 Data Migration | 2026-03-01 | 25000
Phase 2 API Integration | 2026-06-15 | 40000
Phase 3 Security Audit | 2026-09-30 | 15000

## Delay Penalty Waiver

The late delivery penalty is waived if the delay is caused by client-side
change requests submitted after the milestone freeze date. The milestone
freeze date is 14 calendar days before the due date.

## Limitation of Liability

The aggregate liability cap is 1.5 times the total contract value of $480,000.
Consequential damages are excluded in all cases.

## Governing Law

Governing law is the State of Delaware. Disputes are resolved by binding
arbitration in Wilmington, Delaware.

## Termination

Either party may terminate with 60 days written notice. Meridian Data Corp
must return all client data within 15 days of termination.
"""

FINANCIAL_Q3_MD = """# Q3 2026 Financial Review

## Headline Results

Q3 2026 revenue was $12.4M, compared with $10.9M in Q2 2026 and $9.8M in Q3
2025. Gross margin was 68% in Q3 2026 versus 64% in Q2 2026.

Q3 2025 revenue included $0.6M of one-time licensing income. Excluding that
one-time item, Q3 2025 recurring revenue was $9.2M.

## Regional Revenue (Q3 2026)

North America: $7.1M
EMEA: $3.6M
APAC: $1.7M

## Q4 2026 Guidance

Q4 2026 revenue guidance is $13.0M to $13.5M, assuming no new tariffs are
enacted. If new tariffs are enacted, the lower end of guidance drops to
$12.2M.

Operating expenses for Q4 2026 are forecast at $8.1M.

## Cash Position

Cash and equivalents at September 30, 2026 were $21.7M, up from $19.4M at
June 30, 2026. The company had no outstanding debt as of September 30, 2026.
"""

PRODUCT_SPEC_TXT = """Nimbus Tenant Quota Specification

## Supersession Notice

Spec v1.2 (retired June 30, 2026) set the maximum concurrent sessions per
tenant at 500. This value is SUPERSEDED by Spec v2.0, effective July 1, 2026,
which sets the maximum concurrent sessions per tenant at 1200.

## Rate Limits

Standard plan: 100 requests per minute per tenant.
Enterprise plan: 400 requests per minute per tenant.
Rate limit bursts of up to 2x the per-minute limit are allowed for 10 seconds.

## Session Timeouts

Standard plan sessions expire after 30 minutes of inactivity.
Enterprise plan sessions expire after 8 hours of inactivity.

## Audit Log Retention

Standard plan retains audit logs for 90 days. Enterprise plan retains audit
logs for 365 days. Audit logs are immutable and encrypted at rest with AES-256.
"""

CLINICAL_PDF_PAGES = [
    """ORBIT-7 Phase II Clinical Study Protocol

Eligibility and Dosing

This study enrolls adults with moderate chronic inflammatory disease.
Participants aged 18 through 64 receive 20 mg once daily.
Participants aged 65 through 79 receive 10 mg once daily.
Patients aged 80 or older are excluded from the study entirely.

Pregnant participants and participants with active untreated infections are
excluded. Written informed consent is required before screening procedures.
""",
    """ORBIT-7 Renal Criteria and Monitoring

Patients with an estimated glomerular filtration rate (eGFR) below 45
mL/min/1.73m2 are excluded. Patients with eGFR between 45 and 59
mL/min/1.73m2 require a 50 percent dose reduction and weekly renal monitoring.
Patients with eGFR of 60 or higher receive the standard age-based dose.

History of severe hypersensitivity to the study drug is an absolute exclusion
criterion. Antiplatelet therapy is discontinued at least 7 days before the
first dose.
""",
    """ORBIT-7 Endpoints and Schedule

The primary endpoint is the change from baseline in symptom score at week 12.
Secondary endpoints include responder rate at week 8 and quality-of-life score
at week 16. Adverse events are recorded through week 16.

Study visits occur at screening, day 1, week 4, week 8, week 12, and week 16.
The data monitoring committee reviews unblinded safety data every 3 months.
""",
]


API_ERROR_CODES_TXT = """Atlas Platform API Error Codes - Current (v2, effective 2026-01-01)

ERR_ATLAS_4091: Tenant provisioning is still in progress. Poll /v2/tenants/status after 30 seconds.
ERR_ATLAS_4092: Tenant quota exceeded for concurrent sessions. Retry after 60 seconds with exponential backoff.
ERR_ATLAS_4093: Burst rate limit exceeded. Retry after 10 seconds.
ERR_ATLAS_4094: Session token expired. Re-authenticate using the refresh token endpoint /v2/auth/refresh.
ERR_ATLAS_4095: Audit log encryption key rotated. Contact platform support to reissue client credentials.
ERR_ATLAS_4096: Region mismatch between the API gateway and tenant home region. Route the request to the tenant home region.
ERR_ATLAS_4097: Snapshot retention policy locked by compliance freeze. No automatic deletion is permitted.
ERR_ATLAS_4098: Webhook signature verification failed. Recompute the HMAC-SHA256 digest using the current signing secret.
"""

LEGACY_ERROR_CODES_TXT = """Atlas Platform API Error Codes - Legacy v1 (DEPRECATED 2024-06-01)

This document is superseded by the v2 error code catalog and applies only to
legacy integration clients that have not migrated.

ERR_ATLAS_4092: Insufficient permissions for the tenant admin role. Contact the account owner to grant admin scope.
ERR_ATLAS_4093: Legacy API key revoked. Generate a new key in the v1 console.
ERR_ATLAS_4094: Deprecated session cookie rejected. Migrate to bearer tokens.
ERR_ATLAS_4095: Billing account suspended. Contact accounts receivable.
"""

HARDWARE_BOM_MD = """# Veridian S400 Field Station Bill of Materials

## Revision C (superseded July 31, 2026)

SKU VR-S400-INV: Veridian S400 inverter, 400W, 48V DC input.
SKU VR-BAT-12: 12 kWh lithium iron phosphate battery pack.
SKU VR-FW-ED25519: Ed25519 firmware signing module.
SKU VR-MNT-POLE: Galvanized pole mounting bracket rated for 40 kg.

## Revision D (effective August 1, 2026)

SKU VR-FW-ED448: Ed448 firmware signing module replaces VR-FW-ED25519, which is retired.
SKU VR-BAT-12: Capacity increased to 14 kWh for Rev D units manufactured after August 1, 2026.
SKU VR-S400-INV: Unchanged at 400W, 48V DC input.
SKU VR-MNT-POLE: Load rating increased to 55 kg.
"""

COMPLIANCE_MATRIX_DOCX = """# Regional Data Compliance Matrix (Q4 2026)

Region | Data Residency | Standard Retention | Breach Notification
EU | Frankfurt (eu-central-1) | 365 days | 72 hours to supervisory authority
UK | London (eu-west-2) | 365 days | 72 hours to ICO
US-CA | Oregon (us-west-2) | 180 days | 72 hours to California AG
US-NY | Virginia (us-east-1) | 180 days | 24 hours to NYDFS
APAC | Singapore (ap-southeast-1) | 90 days | 72 hours to local regulator

## Health Data Exceptions

For health data in the EU, retention is 3650 days and breach notification is
24 hours to the supervisory authority. For health data in APAC, retention is
365 days and data must remain in Singapore.

## Notes

Standard retention excludes records under legal hold. Legal hold records are
retained indefinitely until written release by Legal Counsel.
"""


def _write_pdf(path: Path, pages: list[str]) -> None:
    """Write a minimal, valid multi-page PDF containing selectable Helvetica text."""
    def esc(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objects: list[bytes] = []
    font_obj = 1
    pages_obj = 2
    first_page_obj = 3
    content_start = first_page_obj + len(pages) * 2
    page_obj_ids = [first_page_obj + i * 2 for i in range(len(pages))]
    content_obj_ids = [first_page_obj + i * 2 + 1 for i in range(len(pages))]

    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(b"")  # placeholder for 1-indexing
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objects.append(
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode("latin-1")
    )

    for pid, cid, text in zip(page_obj_ids, content_obj_ids, pages):
        lines = [line.strip() for line in text.strip().split("\n")]
        ops = ["BT", "/F1 10 Tf", "54 760 Td", "14 TL"]
        for line in lines:
            ops.append(f"({esc(line)}) Tj")
            ops.append("T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        objects.append(
            f"<< /Type /Page /Parent {pages_obj} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_obj} 0 R >> >> "
            f"/Contents {cid} 0 R >>".encode("latin-1")
        )
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream"
        )

    catalog_id = len(objects)
    objects.append(
        f"<< /Type /Catalog /Pages {pages_obj} 0 R >>".encode("latin-1")
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj_id, body in enumerate(objects[1:], start=1):
        offsets.append(len(out))
        out.extend(f"{obj_id} 0 obj\n".encode("latin-1"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects)}\n".encode("latin-1"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objects)} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    path.write_bytes(bytes(out))


def _write_docx(path: Path, text: str) -> None:
    """Write a DOCX with paragraphs and pipe-delimited table rows as real tables."""
    from docx import Document

    doc = Document()
    buffer: list[list[str]] = []

    def flush_table() -> None:
        if not buffer:
            return
        rows = [[cell.strip() for cell in line.split("|")] for line in buffer]
        width = max(len(row) for row in rows)
        table = doc.add_table(rows=len(rows), cols=width)
        for r_idx, row in enumerate(rows):
            for c_idx in range(width):
                table.cell(r_idx, c_idx).text = row[c_idx] if c_idx < len(row) else ""
        buffer.clear()

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if "|" in line:
            buffer.append(line)
            continue
        flush_table()
        if not line:
            continue
        if line.startswith("# "):
            doc.add_heading(line[2:].strip(), level=1)
        elif line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=2)
        else:
            doc.add_paragraph(line)
    flush_table()
    doc.save(path)


def generate_seed_data(target_dir: Path) -> dict[str, Path]:
    """Write all seed documents into target_dir and return filename -> path."""
    target_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {
        "hr_policy.md": target_dir / "hr_policy.md",
        "incident_runbook.txt": target_dir / "incident_runbook.txt",
        "financial_q3.md": target_dir / "financial_q3.md",
        "product_spec.txt": target_dir / "product_spec.txt",
        "vendor_contract.docx": target_dir / "vendor_contract.docx",
        "clinical_protocol.pdf": target_dir / "clinical_protocol.pdf",
        "api_error_codes.txt": target_dir / "api_error_codes.txt",
        "legacy_error_codes.txt": target_dir / "legacy_error_codes.txt",
        "hardware_bom.md": target_dir / "hardware_bom.md",
        "compliance_matrix.docx": target_dir / "compliance_matrix.docx",
    }
    files["hr_policy.md"].write_text(HR_POLICY_MD, encoding="utf-8")
    files["incident_runbook.txt"].write_text(INCIDENT_RUNBOOK_TXT, encoding="utf-8")
    files["financial_q3.md"].write_text(FINANCIAL_Q3_MD, encoding="utf-8")
    files["product_spec.txt"].write_text(PRODUCT_SPEC_TXT, encoding="utf-8")
    files["api_error_codes.txt"].write_text(API_ERROR_CODES_TXT, encoding="utf-8")
    files["legacy_error_codes.txt"].write_text(LEGACY_ERROR_CODES_TXT, encoding="utf-8")
    files["hardware_bom.md"].write_text(HARDWARE_BOM_MD, encoding="utf-8")
    _write_docx(files["vendor_contract.docx"], VENDOR_CONTRACT_DOCX)
    _write_docx(files["compliance_matrix.docx"], COMPLIANCE_MATRIX_DOCX)
    _write_pdf(files["clinical_protocol.pdf"], CLINICAL_PDF_PAGES)
    return files


def get_seed_writers() -> dict[str, Callable[[Path], None]]:
    """Return per-file writer callables (useful for assertions in tests)."""
    return {
        "hr_policy.md": lambda p: p.write_text(HR_POLICY_MD, encoding="utf-8"),
        "incident_runbook.txt": lambda p: p.write_text(INCIDENT_RUNBOOK_TXT, encoding="utf-8"),
        "financial_q3.md": lambda p: p.write_text(FINANCIAL_Q3_MD, encoding="utf-8"),
        "product_spec.txt": lambda p: p.write_text(PRODUCT_SPEC_TXT, encoding="utf-8"),
        "vendor_contract.docx": lambda p: _write_docx(p, VENDOR_CONTRACT_DOCX),
        "compliance_matrix.docx": lambda p: _write_docx(p, COMPLIANCE_MATRIX_DOCX),
        "clinical_protocol.pdf": lambda p: _write_pdf(p, CLINICAL_PDF_PAGES),
        "api_error_codes.txt": lambda p: p.write_text(API_ERROR_CODES_TXT, encoding="utf-8"),
        "legacy_error_codes.txt": lambda p: p.write_text(LEGACY_ERROR_CODES_TXT, encoding="utf-8"),
        "hardware_bom.md": lambda p: p.write_text(HARDWARE_BOM_MD, encoding="utf-8"),
    }
