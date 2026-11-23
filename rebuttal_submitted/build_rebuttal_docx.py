#!/usr/bin/env python3
"""Build a plain, direct Word (.docx) draft of the AAMAS 2027 rebuttal for FedHEP.

Output:
    rebuttal_submitted/AAMAS_2027_Rebuttal_Draft.docx
"""
import os
from typing import List, Optional

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DOCX = os.path.join(_THIS_DIR, "AAMAS_2027_Rebuttal_Draft.docx")

BLACK = RGBColor(0x00, 0x00, 0x00)


def _set_cell_shading(cell, hex_color: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=55, bottom=55, left=75, right=75):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_simple_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_header_bottom_border(row):
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
            f"</w:tcBorders>"
        )
        tcPr.append(tcBorders)


def _prevent_row_split(row):
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def _repeat_header_row(row):
    row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))


def _add_runs(paragraph, text: str, font_size: float = 10.5, force_bold: bool = False):
    cleaned = text.replace("`", "")
    parts = cleaned.split("**")
    for idx, part in enumerate(parts):
        if not part:
            continue
        run = paragraph.add_run(part)
        run.font.name = "Calibri"
        run.font.size = Pt(font_size)
        run.font.color.rgb = BLACK
        if force_bold or (idx % 2 == 1):
            run.bold = True


def add_h1(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    _add_runs(p, text, font_size=12.5, force_bold=True)
    return p


def add_h2(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    _add_runs(p, text, font_size=10.5, force_bold=True)
    return p


def add_body(doc: Document, text: str, space_after: float = 4.5):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.12
    _add_runs(p, text, font_size=10.5)
    return p


def add_bullet(doc: Document, text: str, space_after: float = 3.0):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.22)
    p.paragraph_format.first_line_indent = Inches(-0.15)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.12
    _add_runs(p, "- " + text, font_size=10.5)
    return p


def add_caption(doc: Document, text: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    _add_runs(p, text, font_size=9.5)
    return p


def add_plain_table(
    doc: Document,
    headers: List[str],
    rows: List[List[str]],
    col_widths: Optional[List[float]] = None,
    font_size: float = 8.0,
):
    tbl = doc.add_table(rows=1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_simple_table_borders(tbl)

    hdr_row = tbl.rows[0]
    _repeat_header_row(hdr_row)
    _prevent_row_split(hdr_row)
    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        if col_widths:
            cell.width = Inches(col_widths[c_idx])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, "F2F2F2")
        _set_cell_margins(cell, top=55, bottom=55, left=60, right=60)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(h_text)
        run.bold = True
        run.font.name = "Calibri"
        run.font.size = Pt(font_size)
        run.font.color.rgb = BLACK
    _set_header_bottom_border(hdr_row)

    for row_data in rows:
        row = tbl.add_row()
        _prevent_row_split(row)
        for c_idx, val in enumerate(row_data):
            cell = row.cells[c_idx]
            if col_widths:
                cell.width = Inches(col_widths[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(cell, top=42, bottom=42, left=60, right=60)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            has_bold = "**" in val
            clean_val = val.replace("**", "").replace("`", "")
            run = p.add_run(clean_val)
            run.bold = has_bold
            run.font.name = "Calibri"
            run.font.size = Pt(font_size)
            run.font.color.rgb = BLACK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    return tbl


def build_document() -> Document:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)

    tp = doc.add_paragraph()
    tp.paragraph_format.space_before = Pt(0)
    tp.paragraph_format.space_after = Pt(2)
    _add_runs(tp, "AAMAS 2027 Rebuttal Draft - FedHEP", font_size=14.5, force_bold=True)

    sub = doc.add_paragraph()
    sub.paragraph_format.space_before = Pt(0)
    sub.paragraph_format.space_after = Pt(8)
    _add_runs(sub, "Scores: Proceedings 5 / 4 / 4  |  Findings 6 / 4 / 5", font_size=10.0)

    # Plain Advisor Note
    add_h1(doc, "Note for Advisor (Do Not Paste into OpenReview)")
    add_bullet(
        doc,
        "**New results completed before the deadline:** (1) Submitted FedHEP (topo) evaluated on CIFAR-100 (seed=42, N=15, R=25, E=3, strict fp32) under Matched Open-Set, Matched Closed-Set, matched N=15 2x2 ablations, and cluster-churn telemetry; (2) all five requested baselines (FedAvg-FT, FedRS, FedBABU, FedRoD, IFCA K=3) plus FedAvg, FedRep, and Ditto under Matched Open-Set; (3) rewritten NVIDIA L4 GPU + 4-thread CPU hardware profile; and (4) 3-seed (42, 123, 7) CIFAR-100 and FEMNIST results for a compute-parity fix (Revised FedHEP)."
    )
    add_bullet(
        doc,
        "**Why both Submitted FedHEP and Revised FedHEP appear in the tables:** Under uniform E=3 local epochs, Submitted FedHEP spends 2 epochs on the shared backbone and 1 epoch with the backbone frozen (33% less backbone training than 3-epoch baselines), yielding 44.48% Open-Set mean accuracy vs. 50.79% for FedBABU. Caching final-epoch features restores 3 full backbone epochs (Revised FedHEP) and raises accuracy to 50.13% (40.98% Bottom-10%). Keeping both rows clearly labeled prevents any ambiguity."
    )
    add_bullet(
        doc,
        "**Not yet resolved:** adaptive Byzantine attacks on SCCF, formal privacy guarantees, physical edge hardware measurements (Jetson/RPi), and multi-seed/FEMNIST runs for the five new baselines."
    )

    # General Note
    add_h1(doc, "General Note")
    add_body(
        doc,
        "During the rebuttal period, we re-ran our experiments under uniform local training compute (E=3 local epochs, batch size B=32, strict IEEE fp32) and Matched Open-Set evaluation (every method predicts over all classes without inference-time label masking), implemented all five requested baselines (FedAvg-FT, FedRS, FedBABU, FedRoD, IFCA), ran matched N=15 2x2 ablations separating training masking from inference masking, recorded cluster-churn telemetry, and replaced our hardware profiler with synchronized CUDA-event and 4-thread CPU proxy measurements. All tables below clearly separate the as-submitted FedHEP (topo) from a targeted E=3 compute-parity fix (Revised FedHEP)."
    )

    # ============================================================
    # REVIEWER 1
    # ============================================================
    add_h1(doc, "Response to Reviewer 1")

    add_h2(doc, "1. SCCF Subspace Filtering and Adaptive Byzantine Attacks (W1, Q1-Q2)")
    add_body(
        doc,
        "In the submitted implementation (src/core/aggregator.py), active-class masks are reported by each client rather than verified by the server. SCCF computes cosine-similarity trust weights over each client's active-class rows of the shared classifier head (fc2_root), whereas server-side aggregation combines the full update vector (shared backbone and classifier head) after lower-quartile norm bounding (k = 3.0)."
    )
    add_body(
        doc,
        "Because coordinates outside the active classifier subspace remain in the aggregated update, a Byzantine client could spoof its active-class mask or align with the consensus direction on its active classifier rows while introducing malicious perturbations into the backbone or unexamined classifier rows. Furthermore, we have not yet evaluated SCCF against adaptive attacks (such as subspace-aligned poisoning, ALIE, or Min-Max), and strict E=3 re-runs show robustness degrading at q >= 0.3. Addressing this requires enforcing coordinate-level masking on inactive classifier rows paired with backbone-level robust aggregation and adaptive-attack benchmarks, or explicitly restricting security claims to non-adaptive poisoning."
    )

    add_h2(doc, "2. Scope of Active-Class Logit Masking (W2)")
    add_body(
        doc,
        "Zeroing gradients on unobserved classes prevents negative-gradient interference on absent class rows in the linear classifier head, rather than preserving feature representations in the shared backbone, which still updates from observed classes. We will revise the manuscript text to state classifier-output gradient isolation rather than backbone representation preservation."
    )
    add_body(
        doc,
        "Under Matched Open-Set (N=15, CIFAR-100), isolating training ACLM (Table R2A) yields +0.26 pp (Mild), +0.53 pp (Moderate), and +0.63 pp (Extreme) on submitted topo, with -2.06 pp on IID (-0.19 pp 5-regime mean) where the 2-collaborative + 1-head-only split under-trains the backbone. With full 3-epoch backbone training restored via inline feature caching (Revised FedHEP, 3 seeds, Table R2B), training ACLM adds +0.26 pp (Mild), +0.89 pp (Moderate), and +0.91 pp (Severe)."
    )

    add_h2(doc, "3. Clustering Stability, Privacy Assumptions, and Baseline Distinction (W3, Q3-Q4, Originality)")
    add_bullet(
        doc,
        "**Cluster stability:** In our submitted engine, spherical k-means is triggered by client misalignment (>15% misaligned clients), not re-run every round. Across all 5 CIFAR-100 regimes (seed=42), submitted topo produced 0 re-cluster events and 0.0% client churn (Table R3B). The blend weights mean_simplex_alpha ([local, parent, root]) shift smoothly with data skew: [0.000, 0.003, 0.997] on IID, [0.205, 0.242, 0.553] on Moderate, and [0.717, 0.128, 0.155] on Extreme."
    )
    add_bullet(
        doc,
        "**Privacy assumptions:** Random projections alone do not establish a formal privacy guarantee because the server observes uncompressed backbone and Root/Parent updates alongside client label-support masks. We will remove formal privacy claims and add an explicit Server Visibility table (Table R2C)."
    )
    add_bullet(
        doc,
        "**Remaining clustering evaluations:** We have not yet tested adversarial manipulation of clustering signals (projected deltas or Root-head updates) or run a projection-dimension sensitivity sweep (d_proj) on the random-projection variant."
    )
    add_bullet(
        doc,
        "**Related work and baselines:** We will cite FedRS, FedRoD, FedBABU, IFCA, and FedAvg-FT, clarify how our 3-tier head hierarchy with Binomial MAP-KL simplex weighting differs from two-tier and single-head designs, and compare all five baselines in Table R3A."
    )

    add_h2(doc, "4. 50-Client Partial-Participation Scalability (Q5)")
    add_body(
        doc,
        "Table R1 reports 3-seed CIFAR-100 results under 50-client partial participation (C_p = 0.20, 10 clients/round, R = 40) with both Matched Open-Set and Closed-Set evaluation. The FedHEP column reflects our existing pre-inline-cache 50-client runs without adaptive Byzantine attacks."
    )
    add_caption(doc, "**Table R1.** CIFAR-100 50-Client Partial-Participation Scalability (C_p = 0.20, R = 40, 3 seeds, Avg Acc / Bottom-10%).")
    add_plain_table(
        doc,
        ["Regime", "Eval Protocol", "FedAvg", "FedRep", "Ditto", "FedHEP (50-Client*)"],
        [
            ["Moderate (0.5)", "Matched Open-Set", "31.23 +/- 0.81 / 14.64", "24.42 +/- 0.69 / 9.06", "30.59 +/- 0.32 / 11.40", "**41.48 +/- 0.50 / 23.00**"],
            ["Moderate (0.5)", "Matched Closed-Set", "35.84 +/- 0.52 / 21.17", "24.42 +/- 0.69 / 9.06", "30.59 +/- 0.32 / 11.40", "**42.51 +/- 0.28 / 23.14**"],
            ["Severe (0.1)", "Matched Open-Set", "16.44 +/- 2.07 / 3.99", "40.55 +/- 1.15 / 17.19", "36.28 +/- 1.49 / 15.04", "**47.24 +/- 0.86 / 18.65**"],
            ["Severe (0.1)", "Matched Closed-Set", "30.63 +/- 1.59 / 12.80", "40.55 +/- 1.15 / 17.19", "36.28 +/- 1.49 / 15.04", "**50.81 +/- 0.57 / 24.95**"],
        ],
        col_widths=[1.10, 1.30, 1.05, 1.00, 1.00, 1.05],
        font_size=7.6,
    )
    add_body(
        doc,
        "FedHEP leads FedAvg, FedRep, and Ditto on both average accuracy and Bottom-10% fairness at N=50. Larger client populations (N > 50), imbalanced cluster sizes, non-uniform Byzantine distributions across clusters, and the five newly added baselines at N=50 have not yet been evaluated."
    )

    # ============================================================
    # REVIEWER 2
    # ============================================================
    add_h1(doc, "Response to Reviewer 2")

    add_h2(doc, "1. Matched Open-Set vs. Closed-Set Prediction Rules (W1, Q1)")
    add_body(
        doc,
        "To evaluate every method under an identical prediction rule, we now log Matched Open-Set (primary: all methods predict over all classes unmasked) alongside Matched Closed-Set (secondary: active-class inference masking applied to every method) under strict E=3 and fp32:"
    )
    add_bullet(
        doc,
        "**Exact Submitted FedHEP (topo, CIFAR-100 seed=42, N=15):** Open-Set accuracy is 30.97 / 37.73 / 40.23 / 53.47 / 60.00% (IID to Extreme, mean 44.48%), compared to Closed-Set 30.97 / 37.70 / 40.23 / 53.47 / 60.00% (mean 44.47%). Inference masking changes accuracy by 0.00 pp on IID/Mod/Sev/Ext and -0.03 pp on Mild."
    )
    add_bullet(
        doc,
        "**Effect of E=3 backbone parity (Revised FedHEP):** At total_local_steps = 3, the submitted two-stage split uses 2 collaborative epochs plus 1 frozen-backbone epoch, giving 33% fewer backbone updates than E=3 baselines. Caching penultimate features on epoch 3 restores full 3-epoch backbone updates and raises 3-seed CIFAR-100 Open-Set accuracy to 38.13 +/- 1.07 / 42.59 +/- 0.79 / 46.99 +/- 0.33 / 58.62 +/- 1.43 / 62.76 +/- 0.84%, remaining within 0.33 pp of Closed-Set across all five regimes."
    )
    add_bullet(
        doc,
        "**FEMNIST (C=62, N=15, 3 seeds, Matched Open-Set):** Revised FedHEP achieves 85.07 +/- 0.03% on IID (ahead of SCAFFOLD 84.89%, FedAvg 84.16%, Ditto 83.12%) and stays within 0.07 pp of Closed-Set across all regimes (86.26 / 87.39 / 93.33 / 93.38% from Mild to Extreme), while Ditto reaches 86.81-94.97% on non-IID splits (+0.55 to +1.59 pp) at 1.71x higher wall-clock time (695.1s vs. 407.1s)."
    )

    add_h2(doc, "2. Matched N=15 2x2 Ablation Separating Training vs. Inference Masking (W2, Q1)")
    add_body(
        doc,
        "All ablations were re-run at matched N=15 and logged under both Open-Set (inference mask OFF) and Closed-Set (inference mask ON). Table R2A reports exact submitted topo (seed=42), and Table R2B reports 3-seed Revised FedHEP."
    )
    add_caption(doc, "**Table R2A.** Matched N=15 2x2 Ablation on Exact Submitted FedHEP (topo, CIFAR-100, E=3, seed=42, Acc / B10).")
    add_plain_table(
        doc,
        ["Variant (Protocol)", "Train ACLM", "Infer Mask", "IID", "Mild", "Mod", "Sev", "Ext", "Mean"],
        [
            ["Submitted topo (Open)", "ON", "OFF", "30.97 / 25.00", "37.73 / 30.07", "40.23 / 34.95", "53.47 / 40.60", "60.00 / 43.84", "44.48%"],
            ["Submitted topo (Closed)", "ON", "ON", "30.97 / 25.00", "37.70 / 30.07", "40.23 / 34.95", "53.47 / 40.60", "60.00 / 43.84", "44.47%"],
            ["w/o ACLM (Open)", "OFF", "OFF", "33.03 / 26.75", "37.47 / 31.39", "39.70 / 34.42", "53.77 / 40.82", "59.37 / 44.17", "44.67%"],
            ["w/o Parent (Open)", "ON", "OFF", "32.97 / 27.00", "35.37 / 29.81", "39.63 / 34.62", "54.10 / 42.35", "59.97 / 42.80", "44.41%"],
            ["Pure Infer Mask (Closed - Open)", "--", "--", "+0.00 pp", "-0.03 pp", "+0.00 pp", "+0.00 pp", "+0.00 pp", "-0.01 pp"],
            ["Pure Train ACLM (Open diff)", "--", "--", "-2.06 pp", "+0.26 pp", "+0.53 pp", "-0.30 pp", "+0.63 pp", "-0.19 pp"],
            ["Parent Head (Open diff)", "--", "--", "-2.00 pp", "+2.36 pp", "+0.60 pp", "-0.63 pp", "+0.03 pp", "+0.07 pp"],
        ],
        col_widths=[1.62, 0.48, 0.48, 0.68, 0.68, 0.68, 0.68, 0.68, 0.52],
        font_size=7.2,
    )

    add_caption(doc, "**Table R2B.** Matched N=15 2x2 Ablation on Revised FedHEP (v4, E=3 full backbone parity, CIFAR-100, 3 seeds, Acc +/- std).")
    add_plain_table(
        doc,
        ["Variant (Protocol)", "Train ACLM", "Infer Mask", "IID", "Mild", "Mod", "Sev", "Ext"],
        [
            ["Revised FedHEP (Open)", "ON", "OFF", "38.13 +/- 1.07", "42.59 +/- 0.79", "**46.99 +/- 0.33**", "**58.62 +/- 1.43**", "62.76 +/- 0.84"],
            ["Revised FedHEP (Closed)", "ON", "ON", "38.06 +/- 1.11", "42.92 +/- 0.91", "47.25 +/- 0.22", "58.65 +/- 1.44", "62.76 +/- 0.82"],
            ["w/o ACLM (Open)", "OFF", "OFF", "38.65 +/- 0.27", "42.33 +/- 0.32", "46.10 +/- 0.43", "57.71 +/- 1.73", "62.83 +/- 0.29"],
            ["w/o Parent (Open)", "ON", "OFF", "38.36 +/- 1.31", "41.49 +/- 0.66", "44.88 +/- 0.11", "57.30 +/- 0.94", "62.84 +/- 0.42"],
            ["K=1 Coalition (Open)", "ON", "OFF", "38.08 +/- 0.80", "42.50 +/- 0.29", "46.11 +/- 0.53", "58.36 +/- 1.35", "**63.02 +/- 0.29**"],
            ["K=3 Oracle (Open)", "ON", "OFF", "**38.81 +/- 0.73**", "**43.07 +/- 0.59**", "46.27 +/- 0.46", "58.45 +/- 1.26", "63.01 +/- 0.16"],
            ["Pure Infer Mask (Closed - Open)", "--", "--", "-0.07 pp", "+0.33 pp", "+0.26 pp", "+0.03 pp", "0.00 pp"],
            ["Pure Train ACLM (Open diff)", "--", "--", "-0.52 pp", "+0.26 pp", "+0.89 pp", "+0.91 pp", "-0.07 pp"],
            ["Parent Head (Open diff)", "--", "--", "-0.23 pp", "+1.10 pp", "+2.11 pp", "+1.32 pp", "-0.08 pp"],
        ],
        col_widths=[1.62, 0.48, 0.48, 0.78, 0.78, 0.78, 0.79, 0.79],
        font_size=7.2,
    )
    add_body(
        doc,
        "On submitted topo at E=3, fewer collaborative backbone epochs obscure component gains outside Mild (+2.36 pp Parent) and Moderate (+0.53 pp ACLM, +0.60 pp Parent). With full E=3 backbone parity (Table R2B), both training ACLM (+0.26 to +0.91 pp) and the Parent coalition head (+1.10 to +2.11 pp) improve accuracy across Mild to Severe, while IID and Extreme show near-parity across variants because no sub-coalitions exist under IID and Local heads dominate under Extreme."
    )

    add_h2(doc, "3. Privacy Boundary and Server Visibility (W3, Q2)")
    add_body(
        doc,
        "Because the server receives uncompressed backbone, Root-head, and Parent-head updates alongside client active-class masks, we drop all formal privacy claims and specify exact server visibility in Table R2C."
    )
    add_caption(doc, "**Table R2C.** Server Visibility and Leakage Boundary.")
    add_plain_table(
        doc,
        ["Artifact / Signal", "Sent to Server?", "Protected From?", "Inference Scope"],
        [
            ["Raw images and labels", "No (client-local)", "Server and peers", "Standard FL gradient leakage via shared layers"],
            ["Private head (fc2_local) & alpha_i", "No in Revised; sent in submitted", "Server and peers (if excluded)", "Local specialization stays client-side in Revised"],
            ["Backbone + fc2_root + fc2_parent", "Yes (uncompressed fp32)", "Not private", "Subject to gradient inversion / membership inference"],
            ["Active-class mask / RP sketch", "Yes", "Other peers (non-uniqueness only)", "Server observes client label support |Y_i| and classes"],
        ],
        col_widths=[1.65, 1.35, 1.35, 2.15],
        font_size=7.6,
    )

    add_h2(doc, "4. Reproducible Hardware Profiling and Figure 1 (W4, W5, Q3)")
    add_body(
        doc,
        "We replaced the previous profiling script—which mixed static analytic constants with non-CUDA-event timing—with a strict-fp32 profiler (scripts/paper_v4_hw_profile.py, allow_tf32=False) using torch.cuda.reset_peak_memory_stats(), torch.cuda.max_memory_allocated(), synchronized CUDA events with explicit warmup across forward/backward/optimizer phases, and a 4-thread CPU proxy benchmark (Table R2D). We will also redraw Figure 1 into clearer panels with larger labels and an expanded caption."
    )
    add_caption(doc, "**Table R2D.** Verified Client-Side Hardware Profile (NVIDIA L4 GPU + 4-Thread CPU Proxy, B=32, strict fp32).")
    add_plain_table(
        doc,
        ["Backbone", "Method", "Params (M)", "Peak VRAM (MB)", "L4 GPU (ms/b)", "4-Thr CPU (ms/b)", "Upload / RT (MB)"],
        [
            ["ResNet-9", "FedAvg", "1.67", "101.99", "4.36", "79.28", "6.37 / 12.74"],
            ["ResNet-9", "FedBABU", "1.67", "85.67", "4.34", "75.89", "6.27 / 12.54"],
            ["ResNet-9", "FedRep", "1.67", "85.86", "3.65", "58.81", "6.27 / 12.54"],
            ["ResNet-9", "FedRoD", "1.69", "86.21", "4.64", "73.36", "6.37 / 12.74"],
            ["ResNet-9", "Submitted FedHEP (v2)", "1.72", "86.49", "3.95", "n/a*", "6.56 / 13.03"],
            ["ResNet-9", "Revised FedHEP (v4)", "1.72", "86.62", "5.25", "74.24", "6.47 / 12.94"],
            ["ResNet-9", "IFCA (K=3)", "1.67", "104.52", "5.63", "103.24", "6.37 / 25.47"],
            ["ResNet-9", "Ditto", "3.34", "163.42", "11.83", "152.98", "6.37 / 12.74"],
            ["MobileNetV3-S", "FedAvg", "1.62", "40.30", "17.78", "83.05", "6.18 / 12.36"],
            ["MobileNetV3-S", "FedBABU", "1.62", "35.01", "18.01", "81.91", "3.54 / 7.08"],
            ["MobileNetV3-S", "FedRoD", "2.31", "48.95", "18.39", "84.97", "6.18 / 12.36"],
            ["MobileNetV3-S", "Submitted FedHEP (v2)", "1.83", "42.68", "15.08", "n/a*", "6.96 / 13.53"],
            ["MobileNetV3-S", "Revised FedHEP (v4)", "1.83", "43.20", "18.75", "84.61", "6.57 / 13.14"],
            ["MobileNetV3-S", "IFCA (K=3)", "1.62", "59.78", "23.32", "115.07", "6.18 / 24.72"],
            ["MobileNetV3-S", "Ditto", "3.24", "70.10", "55.12", "178.80", "6.18 / 12.36"],
        ],
        col_widths=[0.90, 1.35, 0.65, 0.88, 0.85, 0.92, 0.95],
        font_size=7.4,
    )
    add_body(
        doc,
        "*v2 was profiled on L4 GPU alongside v4; the 4-thread CPU proxy sweep ran on v4 and the six primary baselines."
    )

    # ============================================================
    # REVIEWER 3
    # ============================================================
    add_h1(doc, "Response to Reviewer 3")

    add_h2(doc, "1. Missing Citations, New Baselines, and Fair Prediction Rule (#1, #2)")
    add_body(
        doc,
        "We will cite FedRS (restricted softmax), FedRoD, IFCA, FedBABU, and FedAvg-FT in the Related Work and method comparisons. We implemented all five baselines (evaluating canonical FedBABU using aggregated global body weights followed by 3-epoch head fine-tuning) and benchmarked all nine methods on CIFAR-100 (seed=42, N=15, E=3, strict fp32) under Matched Open-Set (Table R3A)."
    )
    add_caption(doc, "**Table R3A.** CIFAR-100 (seed=42, N=15, E=3, strict fp32) - Matched Open-Set (Acc / Bottom-10% over all 100 classes).")
    add_plain_table(
        doc,
        ["Method", "IID", "Mild", "Mod", "Sev", "Ext", "5-Reg Acc", "5-Reg B10"],
        [
            ["FedBABU (+3 ep FT)", "**40.70 / 35.50**", "**45.90 / 34.73**", "**47.60 / 41.05**", "57.97 / 46.54", "61.80 / 43.75", "**50.79%**", "40.31%"],
            ["Revised FedHEP (v4)*", "39.63 / 34.75", "43.70 / 32.35", "46.57 / 39.92", "**59.13 / 49.31**", "61.60 / 48.56", "50.13%", "**40.98%**"],
            ["FedAvg-FT (+3 ep FT)", "35.63 / 30.50", "40.73 / 32.12", "43.33 / 37.61", "56.67 / 45.35", "**62.47 / 49.08**", "47.77%", "38.93%"],
            ["FedRoD", "33.00 / 27.00", "40.70 / 30.94", "44.67 / 38.68", "56.13 / 46.44", "60.73 / 45.62", "47.05%", "37.74%"],
            ["Ditto", "30.67 / 25.25", "37.50 / 28.81", "42.10 / 35.97", "56.87 / 44.71", "60.60 / 47.10", "45.55%", "36.37%"],
            ["Submitted FedHEP (topo)", "30.97 / 25.00", "37.73 / 30.07", "40.23 / 34.95", "53.47 / 40.60", "60.00 / 43.84", "44.48%", "34.89%"],
            ["FedRS", "40.27 / 34.75", "39.43 / 34.94", "38.90 / 33.05", "31.37 / 20.83", "29.23 / 14.89", "35.84%", "27.69%"],
            ["FedAvg", "38.13 / 32.25", "36.87 / 26.99", "37.03 / 30.90", "31.37 / 18.38", "28.77 / 18.40", "34.43%", "25.38%"],
            ["FedRep", "14.40 / 10.25", "23.03 / 17.67", "29.53 / 23.66", "48.57 / 37.01", "56.47 / 40.10", "34.40%", "25.74%"],
            ["IFCA (K=3)", "28.20 / 22.00", "28.27 / 21.92", "31.27 / 23.86", "34.27 / 24.15", "37.63 / 18.34", "31.93%", "22.05%"],
        ],
        col_widths=[1.35, 0.77, 0.77, 0.77, 0.77, 0.77, 0.65, 0.65],
        font_size=7.2,
    )
    add_body(
        doc,
        "*Revised FedHEP (v4) restores full 3-epoch backbone updates via inline feature caching. Under E=3 parity, submitted topo averages 44.48% (ahead of FedRS, FedAvg, FedRep, and IFCA K=3, but behind FedBABU, FedAvg-FT, FedRoD, and Ditto). Revised FedHEP reaches 50.13% average accuracy and 40.98% 5-regime Bottom-10% fairness (highest among all 9 methods), exceeding FedBABU on Severe accuracy (+1.16 pp), Severe Bottom-10% (+2.77 pp), and Extreme Bottom-10% (+4.81 pp) without deployment fine-tuning, while trailing FedBABU on IID-Moderate. Multi-seed (123, 7), FEMNIST, and 50-client runs for the five newly added baselines have not yet been completed."
    )

    add_h2(doc, "2. Privacy Claims (#3), Byzantine Defense (#4), and Profiling Terminology (#5)")
    add_bullet(
        doc,
        "**Privacy (#3):** Formal privacy guarantees are removed in favor of the explicit visibility specification in Table R2C."
    )
    add_bullet(
        doc,
        "**Byzantine defense (#4):** SCCF has not yet been evaluated against adaptive attacks, and inactive classifier coordinates remain in the aggregated update. Fixing this requires restricting updates at the coordinate level alongside backbone robust filtering in a future revision."
    )
    add_bullet(
        doc,
        "**Profiling terminology (#5):** We drop the term 'on-device' throughout the paper because we have not benchmarked on Jetson, Raspberry Pi, or mobile phones. We report NVIDIA L4 GPU and 4-thread CPU proxy numbers instead (Table R2D: Revised FedHEP runs 2.25x faster than Ditto on L4 ResNet-9, 2.94x faster on L4 MobileNetV3-Small, and 2.06x-2.11x faster on 4-thread CPU, with 47% less ResNet-9 GPU VRAM and ~47-49% lower round-trip communication payload than IFCA)."
    )

    add_h2(doc, "3. Cluster Identity Stability and Churn Across Rounds (#6)")
    add_body(
        doc,
        "In our implementation, spherical k-means is not executed every round; re-clustering triggers only when >15% of clients become misaligned with their assigned centroids. Measuring exact cluster-assignment switches on CIFAR-100 (seed=42) shows 0 re-cluster events and 0.0% churn across all five regimes for submitted topo (Table R3B). To prevent label permutation whenever misalignment triggers re-clustering under non-stationary distributions, the revised clustering stage also applies Hungarian maximum-overlap matching (linear_sum_assignment) across re-clustering events."
    )
    add_caption(doc, "**Table R3B.** Submitted FedHEP (topo) Cluster Stability and Simplex Telemetry (CIFAR-100, seed=42).")
    add_plain_table(
        doc,
        ["Regime", "Re-Cluster Events", "Mean Churn / Event", "Churn / Round", "Mean Simplex Alpha [local, parent, root]"],
        [
            ["IID (inf)", "0", "0.0000 (0.0%)", "0.0000 (0.00%)", "[0.000, 0.003, 0.997]"],
            ["Mild (1.0)", "0", "0.0000 (0.0%)", "0.0000 (0.00%)", "[0.080, 0.197, 0.722]"],
            ["Moderate (0.5)", "0", "0.0000 (0.0%)", "0.0000 (0.00%)", "[0.205, 0.242, 0.553]"],
            ["Severe (0.1)", "0", "0.0000 (0.0%)", "0.0000 (0.00%)", "[0.597, 0.173, 0.230]"],
            ["Extreme (0.05)", "0", "0.0000 (0.0%)", "0.0000 (0.00%)", "[0.717, 0.128, 0.155]"],
        ],
        col_widths=[1.15, 1.15, 1.25, 1.10, 1.85],
        font_size=7.8,
    )

    # Appendix
    add_h1(doc, "Appendix: Experiment Status for Internal Planning (Do Not Paste)")
    add_plain_table(
        doc,
        ["Experiment / Revision Item", "Current State", "Est. L4 Time", "Notes"],
        [
            ["Submitted topo Open-Set, 2x2 Ablation, Churn (seed=42)", "Completed", "Done (42m T4)", "Grounds Tables R2A, R3A, R3B"],
            ["5 New Baselines CIFAR-100 (seed=42) + v4 (3 seeds)", "Completed", "Done", "Supports Tables R2B and R3A"],
            ["L4 GPU + 4-Thread CPU Hardware Profile", "Completed", "Done", "Supports Table R2D"],
            ["Track 3 (N=50), Track 4 (MobileNetV3), Track 5 v4 churn (s42)", "Pending run", "~1.5-2 hours", "Completes 5 new baselines on N=50 & MobileNetV3"],
            ["3-seed CIFAR-100 & FEMNIST for 5 new baselines", "Pending run", "~3-4 hours", "Full multi-seed coverage for resubmission"],
            ["SCCF adaptive defense redesign + ALIE/Min-Max eval", "Pending work", "Method work", "Required before claiming adaptive robustness"],
            ["Physical edge benchmark (Jetson/RPi) & Figure 1 redraw", "Pending work", "HW / writing", "Drop 'on-device' now; redraw Figure 1"],
        ],
        col_widths=[2.00, 0.90, 0.95, 2.65],
        font_size=7.6,
    )

    os.makedirs(os.path.dirname(OUT_DOCX), exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Saved Word rebuttal draft -> {OUT_DOCX} ({os.path.getsize(OUT_DOCX)} bytes)")
    return doc


if __name__ == "__main__":
    build_document()
