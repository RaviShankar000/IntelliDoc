import os
from pathlib import Path
import fitz # PyMuPDF

def generate_sample_pdf(output_path: Path) -> Path:
    """
    Generates a realistic multi-page PDF document (Acme Corp 2025 Annual Financial & Technical Report)
    for immediate out-of-the-box demonstration of IntelliDoc RAG & Agentic workflows.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return output_path

    doc = fitz.open()

    pages_data = [
        {
            "title": "ACME CORPORATION — 2025 ANNUAL REPORT & STRATEGIC OVERVIEW",
            "subtitle": "Section 1: Executive Summary & Corporate Governance",
            "content": """
1. EXECUTIVE SUMMARY

Acme Corporation achieved remarkable growth in fiscal year 2025, driven by enterprise adoption of our cloud software suite and AI-powered intelligence platform. 

Key Operational Highlights for 2025:
- Total Annual Revenue: $485.5 million, representing a 28% increase year-over-year compared to $379.3 million in 2024.
- Net Income: $92.4 million, up from $64.1 million in 2024.
- Gross Margin expanded by 320 basis points to 74.5%.
- Research & Development investment increased to $112 million, focusing on agentic automation and secure vector retrieval architecture.

"Our commitment to high-precision software infrastructure enabled unprecedented expansion across North America and European enterprise markets," stated CEO Jane Doe in her annual address to shareholders.

Corporate Structure:
Acme Corporation operates three primary business divisions: Enterprise Cloud Solutions, Data Analytics & AI Tools, and Global Professional Services.
            """
        },
        {
            "title": "SECTION 2: QUARTERLY FINANCIAL BREAKDOWN",
            "subtitle": "Detailed Quarterly Revenue and Expense Breakdown for 2024 and 2025",
            "content": """
2. QUARTERLY FINANCIAL PERFORMANCE

2.1 Revenue Breakdown by Quarter (Fiscal Year 2025 vs 2024)

- Quarter 1 (Q1 2025):
  - Q1 2025 Revenue: $110.2 million
  - Q1 2024 Revenue: $88.5 million
  - Growth Driver: Early renewals of enterprise SaaS contracts and introduction of IntelliDoc Enterprise tier.

- Quarter 2 (Q2 2025):
  - Q2 2025 Revenue: $118.6 million
  - Q2 2024 Revenue: $92.1 million
  - Growth Driver: Expansion in Asia-Pacific financial services sector.

- Quarter 3 (Q3 2025):
  - Q3 2025 Revenue: $126.4 million
  - Q3 2024 Revenue: $96.8 million
  - Main Reasons for Q3 Revenue Growth: Launch of the Next-Gen Hybrid Search Engine, 45% increase in high-margin AI subscription tiers, and major multi-year contract wins with top-tier healthcare organizations.

- Quarter 4 (Q4 2025):
  - Q4 2025 Revenue: $130.3 million
  - Q4 2024 Revenue: $101.9 million
  - Growth Driver: Strong end-of-year enterprise expansion and multi-cloud integration services.

2.2 Operating Expenses Summary
Total Operating Expenses for 2025 were $269.1 million:
- Sales & Marketing (S&M): $108.5 million (40.3% of total OpEx)
- Research & Development (R&D): $112.0 million (41.6% of total OpEx)
- General & Administrative (G&A): $48.6 million (18.1% of total OpEx)
            """
        },
        {
            "title": "SECTION 3: TECHNOLOGY ROADMAP & RAG ARCHITECTURE",
            "subtitle": "System Infrastructure, Artificial Intelligence, and Document Retrieval",
            "content": """
3. TECHNOLOGY ROADMAP AND ARTIFICIAL INTELLIGENCE STRATEGY

3.1 Agentic AI & Advanced RAG Infrastructure
During 2025, Acme Engineering deployed the IntelliDoc Agentic Architecture across customer operations. The core architecture integrates:
1. Hybrid Vector & BM25 Keyword Search: Combines dense semantic similarity (ChromaDB) with BM25 sparse keyword matching using Reciprocal Rank Fusion (RRF).
2. Cross-Encoder Reranking: Reranks candidate document chunks to ensure maximum context precision before passing tokens to the large language model.
3. Contextual Compression: Automatically strips irrelevant sentences from retrieved passages to minimize context window bloat and latency.
4. LangGraph Multi-Step Orchestration: Uses stateful agent graphs to decompose complex multi-part user queries into targeted sub-questions.

3.2 Error Code and Troubleshooting Specifications
For technical operations teams, the platform introduces standardized diagnostic codes:
- Error Code ERR-404-AUTH: Indicates OAuth2 token expiration or invalid JWT claim in the security subsystem. Resolution: Force token refresh via Auth Gateway.
- Error Code ERR-502-VEC: Indicates vector database index timeout or connection pool exhaustion. Resolution: Increase max_connections pool size in ChromaDB configuration.
- Error Code ERR-509-RERANK: Indicates cross-encoder model latency exceeding 1500ms timeout threshold. Resolution: Enable GPU acceleration or switch to lightweight model.
            """
        },
        {
            "title": "SECTION 4: RISK FACTORS & GOVERNANCE",
            "subtitle": "Regulatory Compliance, Data Security, and Cybersecurity Risks",
            "content": """
4. RISK FACTORS AND GOVERNANCE

4.1 Data Privacy & Cybersecurity Vulnerabilities
As Acme expands its cloud footprint, potential risk factors include:
- Regulatory Compliance: Evolving data protection laws (GDPR, CCPA, EU AI Act) require continuous auditing of document processing pipelines.
- Third-Party API Dependencies: Reliance on external LLM gateways (such as OpenRouter or OpenAI) exposes operations to third-party rate limits, outage risks, and network latency.
- Mitigation Strategy: Acme implements strict payload encryption, sandboxed code execution for agent tools, and multi-provider failover routing.

4.2 Capital Allocation and Future Guidance
For fiscal year 2026, Acme projects total revenue between $580 million and $610 million, with continued R&D investment in local embedding models and structure-aware PageIndex retrieval techniques.
            """
        }
    ]

    for p_idx, page_info in enumerate(pages_data):
        page = doc.new_page(width=612, height=792) # Standard Letter size
        
        # Header title
        rect_title = fitz.Rect(50, 40, 562, 80)
        page.insert_textbox(rect_title, page_info["title"], fontsize=14, fontname="helvetica-bold", color=(0.1, 0.2, 0.5))
        
        # Subtitle line
        rect_sub = fitz.Rect(50, 85, 562, 110)
        page.insert_textbox(rect_sub, page_info["subtitle"], fontsize=10, fontname="helvetica-oblique", color=(0.3, 0.3, 0.3))
        
        # Divider line
        shape = page.new_shape()
        shape.draw_line(fitz.Point(50, 115), fitz.Point(562, 115))
        shape.finish(color=(0.8, 0.8, 0.8), width=1)
        shape.commit()

        # Content text
        rect_body = fitz.Rect(50, 130, 562, 720)
        page.insert_textbox(rect_body, page_info["content"].strip(), fontsize=10, fontname="helvetica", color=(0.1, 0.1, 0.1), align=0)

        # Footer page number
        rect_footer = fitz.Rect(50, 740, 562, 765)
        page.insert_textbox(rect_footer, f"Page {p_idx + 1} of {len(pages_data)}  |  Acme Corp Confidential 2025", fontsize=9, fontname="helvetica", color=(0.5, 0.5, 0.5), align=2)

    doc.save(str(output_path))
    doc.close()
    return output_path
