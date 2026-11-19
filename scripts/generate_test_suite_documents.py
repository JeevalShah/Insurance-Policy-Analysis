"""
generate_test_suite_documents.py

Generates the complete Sentra Engine test document suite across both .docx and .txt formats.
These test documents rigorously validate:
- Scenario 1: Parent Regulatory Document (Baseline v1)
- Scenario 2: Policy Document v1 (Compliant & Conflicting clauses)
- Scenario 3: Policy Document v2 (Incremental Modification & Resolution)
- Scenario 4: Policy Document v2 Identical Re-upload (0-cost fast path)
- Scenario 5: Regulatory Amendment Circular (Baseline v2 Overlay)
- Scenario 6: Multi-User Isolated Policy (User B namespace)
"""

import os
import zipfile

DOCS_DIR = os.path.abspath("test_documents")
os.makedirs(DOCS_DIR, exist_ok=True)


def create_docx_file(file_path: str, title: str, sections: list):
    """
    Creates a standards-compliant OpenXML (.docx) file using the zipfile module.
    Generates genuine Word XML that opens cleanly in Word, LibreOffice, and docx parsers.
    """
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
        '  <Default Extension="xml" ContentType="application/xml"/>\n'
        '  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>\n'
        '</Types>'
    )

    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>\n'
        '</Relationships>'
    )

    body_elements = []
    # Title paragraph
    body_elements.append(
        f'<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="32"/><w:color w:val="0F172A"/></w:rPr><w:t>{title}</w:t></w:r></w:p>'
    )
    body_elements.append('<w:p/>')

    for heading, text in sections:
        # Heading paragraph
        body_elements.append(
            f'<w:p><w:pPr><w:spacing w:before="240" w:after="80"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="24"/><w:color w:val="1E3A8A"/></w:rPr><w:t>{heading}</w:t></w:r></w:p>'
        )
        # Content paragraph
        body_elements.append(
            f'<w:p><w:pPr><w:spacing w:after="160"/></w:pPr><w:r><w:rPr><w:sz w:val="22"/><w:color w:val="334155"/></w:rPr><w:t>{text}</w:t></w:r></w:p>'
        )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">\n'
        f'  <w:body>\n{"".join(body_elements)}\n  </w:body>\n'
        '</w:document>'
    )

    with zipfile.ZipFile(file_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("word/document.xml", document_xml)


def create_txt_file(file_path: str, title: str, sections: list):
    """Creates a formatted text file structured for the hierarchical clause parser."""
    lines = [f"=== {title.upper()} ===", ""]
    for heading, text in sections:
        lines.append(heading)
        lines.append(text)
        lines.append("")
    with open(file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# Document 1: IRDAI Health Master Regulation 2026 (Regulatory Baseline Parent)
DOC_01_SECTIONS = [
    (
        "1.1 SCOPE_AND_APPLICABILITY",
        "These regulations govern all registered general and health insurance companies operating within the Republic of India. Every health insurance indemnity contract issued or renewed must strictly comply with the minimum standards set forth herein."
    ),
    (
        "2.1 PRE_EXISTING_CONDITIONS",
        "Pre-existing diseases and medical conditions declared by the policyholder shall be subject to a mandatory waiting period not exceeding twenty-four (24) months from the date of policy inception. Any policy clause imposing a waiting period greater than 24 months is illegal and void."
    ),
    (
        "3.1 CLAIMS_INTIMATION",
        "Insurers and their Third Party Administrators (TPAs) must acknowledge all cashless and reimbursement claim intimations in writing within 24 hours of receipt."
    ),
    (
        "3.2 GRACE_PERIOD",
        "A mandatory grace period of not less than thirty (30) consecutive calendar days shall be allowed for payment of renewal premiums across all retail health policies."
    ),
    (
        "4.1 AYUSH_TREATMENTS",
        "All indemnity health insurance policies shall provide equal coverage for in-patient medical hospitalization incurred under recognized AYUSH (Ayurveda, Yoga, Naturopathy, Unani, Siddha, and Homeopathy) systems in government or accredited hospitals."
    ),
    (
        "5.1 GRIEVANCE_RESOLUTION",
        "The insurer must resolve policyholder complaints and claims disputes within a statutory maximum turnaround time of thirty (30) days from receipt of grievance."
    ),
    (
        "6.1 SUICIDE_EXCLUSION",
        "Exclusion for death or hospitalization resulting from attempted suicide or intentional self-inflicted injury shall be strictly limited to twelve (12) months from the commencement date of the initial policy."
    )
]

# Document 2: StarCare Comprehensive Health Policy v1 (Initial Baseline with Conflicts)
DOC_02_SECTIONS = [
    (
        "1.1 INSURING_AGREEMENT",
        "This contract provides hospitalization and inpatient medical expenses indemnity up to the maximum Sum Insured specified in the Policy Schedule."
    ),
    (
        "2.1 PRE_EXISTING_EXCLUSION",
        "Cover for any pre-existing disease or medical condition shall be strictly excluded for a mandatory waiting period of thirty-six (36) months from policy inception."
    ),
    (
        "3.1 CLAIMS_PROCEDURE",
        "The insured must submit written intimation of hospitalization to the Company or its designated TPA within 24 hours of hospital admission."
    ),
    (
        "4.1 PREMIUM_RENEWAL",
        "A grace period of fifteen (15) calendar days from the due date is allowed for payment of renewal premium."
    ),
    (
        "5.1 ALTERNATIVE_MEDICINE",
        "Expenses incurred on non-allopathic treatments, including Ayurveda, Homeopathy, Unani, Siddha, and Naturopathy (AYUSH), are strictly excluded from coverage."
    ),
    (
        "6.1 GENERAL_EXCLUSIONS",
        "The Company shall not be liable for hospitalization expenses arising directly from war, invasion, radiation, chemical contamination, or civil rebellion."
    )
]

# Document 3: StarCare Comprehensive Health Policy v2 (Amended & Fully Compliant)
DOC_03_SECTIONS = [
    (
        "1.1 INSURING_AGREEMENT",
        "This contract provides hospitalization and inpatient medical expenses indemnity up to the maximum Sum Insured specified in the Policy Schedule."
    ),
    (
        "2.1 PRE_EXISTING_EXCLUSION",
        "Cover for any declared pre-existing disease shall be subject to a waiting period of twenty-four (24) months from policy inception."
    ),
    (
        "3.1 CLAIMS_PROCEDURE",
        "The insured must submit written intimation of hospitalization to the Company or its designated TPA within 24 hours of hospital admission."
    ),
    (
        "4.1 PREMIUM_RENEWAL",
        "A grace period of thirty (30) calendar days from the renewal due date is allowed for payment of renewal premium."
    ),
    (
        "5.2 AYUSH_BENEFIT",
        "Inpatient hospital treatments undergone in recognized government or accredited AYUSH healthcare facilities shall be covered up to the full Sum Insured on par with allopathic care."
    ),
    (
        "6.1 GENERAL_EXCLUSIONS",
        "The Company shall not be liable for hospitalization expenses arising directly from war, invasion, radiation, chemical contamination, or civil rebellion."
    ),
    (
        "7.1 PREVENTIVE_WELLNESS",
        "The insured person is entitled to one complimentary preventive health checkup and diagnostic screening per policy year at network diagnostic centers."
    )
]

# Document 5: IRDAI Amendment Circular 2027 (Overlay Circular)
DOC_05_SECTIONS = [
    (
        "1.1 MENTAL_HEALTH_PARITY",
        "Insurers shall not discriminate against mental illness. All health insurance indemnity policies must cover mental healthcare on terms identical to physical ailments, without sub-limits."
    ),
    (
        "2.1 EXPEDITED_GRIEVANCE",
        "The maximum turnaround time for resolution of customer claim grievances is hereby reduced from thirty (30) days to fifteen (15) days."
    )
]

# Document 6: Rival Shield Health Policy (User B Private Namespace)
DOC_06_SECTIONS = [
    (
        "1.1 PROPRIETARY_AGREEMENT",
        "This is a proprietary health indemnity policy issued exclusively by Rival General Insurance Company for corporate employee groups."
    ),
    (
        "2.1 WAITING_PERIOD_CORPORATE",
        "Pre-existing diseases are covered after a reduced twelve (12) months corporate waiting period."
    ),
    (
        "3.1 CLAIMS_SUBMISSION",
        "Claims must be intimated through the mobile portal within forty-eight (48) hours of discharge."
    )
]


def generate_all():
    docs_to_build = [
        ("DOC_01_IRDAI_Health_Master_Regulation_2026", "IRDAI Health Master Regulation 2026", DOC_01_SECTIONS),
        ("DOC_02_StarCare_Health_Policy_v1_Baseline", "StarCare Comprehensive Health Policy v1", DOC_02_SECTIONS),
        ("DOC_03_StarCare_Health_Policy_v2_Amended", "StarCare Comprehensive Health Policy v2", DOC_03_SECTIONS),
        ("DOC_04_StarCare_Health_Policy_v2_Identical_Reupload", "StarCare Comprehensive Health Policy v2", DOC_03_SECTIONS),
        ("DOC_05_IRDAI_Amendment_MentalHealth_2027", "IRDAI Master Circular Amendment 2027", DOC_05_SECTIONS),
        ("DOC_06_Rival_Shield_Health_Policy_UserB", "Rival Shield Health Policy 2026", DOC_06_SECTIONS),
    ]

    print("Generating test suite documents in test_documents/ ...")
    for base_name, title, sections in docs_to_build:
        docx_path = os.path.join(DOCS_DIR, f"{base_name}.docx")
        txt_path = os.path.join(DOCS_DIR, f"{base_name}.txt")

        create_docx_file(docx_path, title, sections)
        create_txt_file(txt_path, title, sections)
        print(f"  + Generated: {base_name}.docx ({os.path.getsize(docx_path):,} bytes) & {base_name}.txt ({os.path.getsize(txt_path):,} bytes)")

    print(f"\nSuccessfully created {len(docs_to_build) * 2} files in: {DOCS_DIR}")


if __name__ == "__main__":
    generate_all()
