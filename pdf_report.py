"""
pdf_report.py
-------------
Generates a professional PDF radiology-style report combining:
- Patient/study info
- Original X-ray image
- Grad-CAM heatmap overlay (if available)
- AI prediction + probability distribution
- Findings, recommendation, similar cases
- Disclaimer

Uses reportlab (pip install reportlab).
"""

import os
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage,
    Table, TableStyle, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT

PRIMARY_COLOR = colors.HexColor("#0b3d62")
ACCENT_COLOR = colors.HexColor("#0e7c9f")
WARNING_COLOR = colors.HexColor("#b8860b")
TEXT_COLOR = colors.HexColor("#1f2933")


def build_pdf_report(output_path, image_path, heatmap_path, pred_label,
                      confidence, probs, classes, template, similar_cases,
                      patient_info=None):
    """
    output_path: where to save the PDF
    image_path: original X-ray image path
    heatmap_path: Grad-CAM overlay image path (or None to skip)
    pred_label, confidence, probs, classes: model output
    template: dict with 'summary' and 'recommendation' keys
    similar_cases: list of dicts with 'filename' and 'findings'
    patient_info: optional dict with keys 'name', 'age', 'gender'
    """
    doc = SimpleDocTemplate(
        output_path, pagesize=A4,
        topMargin=18 * mm, bottomMargin=16 * mm,
        leftMargin=18 * mm, rightMargin=18 * mm
    )
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TitleStyle", parent=styles["Title"], fontSize=18,
        textColor=PRIMARY_COLOR, alignment=TA_CENTER, spaceAfter=2
    )
    subtitle_style = ParagraphStyle(
        "SubtitleStyle", parent=styles["Normal"], fontSize=9,
        textColor=colors.grey, alignment=TA_CENTER, spaceAfter=10
    )
    section_style = ParagraphStyle(
        "SectionStyle", parent=styles["Heading2"], fontSize=12,
        textColor=ACCENT_COLOR, spaceBefore=12, spaceAfter=4
    )
    body_style = ParagraphStyle(
        "BodyStyle", parent=styles["Normal"], fontSize=10,
        textColor=TEXT_COLOR, leading=14
    )
    warning_style = ParagraphStyle(
        "WarningStyle", parent=styles["Normal"], fontSize=9,
        textColor=WARNING_COLOR, leading=13
    )

    elements = []

    elements.append(Paragraph("RadioScan AI — Chest X-Ray Screening Report", title_style))
    elements.append(Paragraph(
        "Offline AI Screening Module &nbsp;|&nbsp; DenseNet121 &nbsp;|&nbsp; Research/Screening Use Only",
        subtitle_style
    ))
    elements.append(HRFlowable(width="100%", color=ACCENT_COLOR, thickness=1.2))
    elements.append(Spacer(1, 10))

    # Patient info table (if provided)
    if patient_info and any(patient_info.values()):
        elements.append(Paragraph("PATIENT INFORMATION", section_style))
        patient_data = [
            ["Name:", patient_info.get("name") or "—"],
            ["Age:", patient_info.get("age") or "—"],
            ["Gender:", patient_info.get("gender") or "—"],
            ["Referring Doctor:", patient_info.get("doctor") or "—"],
        ]
        patient_table = Table(patient_data, colWidths=[110, 350])
        patient_table.setStyle(TableStyle([
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("TEXTCOLOR", (0, 0), (0, -1), colors.grey),
            ("TEXTCOLOR", (1, 0), (1, -1), TEXT_COLOR),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        elements.append(patient_table)
        elements.append(Spacer(1, 8))

    # Study info table
    info_data = [
        ["Report Generated:", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        ["Image File:", os.path.basename(image_path)],
        ["Modality:", "Chest X-Ray (PA/AP)"],
        ["Analysis Mode:", "Offline AI-Assisted Screening"],
    ]
    info_table = Table(info_data, colWidths=[110, 350])
    info_table.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.grey),
        ("TEXTCOLOR", (1, 0), (1, -1), TEXT_COLOR),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    elements.append(info_table)
    elements.append(Spacer(1, 10))

    # Images side by side
    elements.append(Paragraph("X-RAY IMAGE & AI ATTENTION MAP", section_style))
    img_row = []
    img_w, img_h = 75 * mm, 75 * mm
    img_row.append(RLImage(image_path, width=img_w, height=img_h))
    if heatmap_path and os.path.exists(heatmap_path):
        img_row.append(RLImage(heatmap_path, width=img_w, height=img_h))
    img_table = Table([img_row], colWidths=[img_w + 6] * len(img_row))
    img_table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    elements.append(img_table)

    caption_row = ["Original X-Ray"]
    if heatmap_path and os.path.exists(heatmap_path):
        caption_row.append("Grad-CAM Attention Map")
    cap_style = ParagraphStyle("cap", parent=styles["Normal"], fontSize=8,
                                textColor=colors.grey, alignment=TA_CENTER)
    cap_table = Table([[Paragraph(c, cap_style) for c in caption_row]],
                       colWidths=[img_w + 6] * len(caption_row))
    elements.append(cap_table)
    elements.append(Spacer(1, 8))

    # AI Prediction
    elements.append(Paragraph("AI PREDICTION", section_style))
    elements.append(Paragraph(
        f"<b>{pred_label}</b> &nbsp;&mdash;&nbsp; Confidence: {confidence:.1f}%",
        body_style
    ))
    elements.append(Spacer(1, 4))

    prob_data = [["Class", "Probability"]]
    for i, cls in enumerate(classes):
        prob_data.append([cls, f"{probs[i]*100:.1f}%"])
    prob_table = Table(prob_data, colWidths=[200, 100])
    prob_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_COLOR),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ]))
    elements.append(prob_table)
    elements.append(Spacer(1, 8))

    # Findings + Recommendation
    elements.append(Paragraph("FINDINGS SUMMARY", section_style))
    elements.append(Paragraph(template["summary"], body_style))
    elements.append(Paragraph("RECOMMENDATION", section_style))
    elements.append(Paragraph(template["recommendation"], body_style))

    # Similar cases
    if similar_cases:
        elements.append(Paragraph("SIMILAR REFERENCE CASES", section_style))
        for case in similar_cases:
            elements.append(Paragraph(
                f"<b>{case['filename']}:</b> {case['findings'][:200]}...", body_style
            ))
            elements.append(Spacer(1, 3))

    # Disclaimer
    elements.append(Spacer(1, 10))
    elements.append(HRFlowable(width="100%", color=colors.lightgrey, thickness=0.8))
    elements.append(Spacer(1, 6))
    elements.append(Paragraph("DISCLAIMER", section_style))
    elements.append(Paragraph(
        "This is an offline AI screening tool, NOT a diagnostic device. "
        "'Silicosis_Pattern' predictions are proxy-based (built from Fibrosis/Nodule "
        "radiological features) and do NOT constitute a confirmed diagnosis. All "
        "findings require review by a qualified radiologist or pulmonologist, "
        "together with the patient's clinical and occupational history.",
        warning_style
    ))

    doc.build(elements)
    return output_path