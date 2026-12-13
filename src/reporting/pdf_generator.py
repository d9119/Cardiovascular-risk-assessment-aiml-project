import os
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Image, Spacer, Table, TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors

from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.piecharts import Pie


# ----------------------------
# Styles & Constants
# ----------------------------
STYLES = getSampleStyleSheet()

TITLE_STYLE = ParagraphStyle(
    "TitleStyle",
    parent=STYLES["Title"],
    alignment=1
)

DISCLAIMER = (
    "This report is generated using an AI-based clinical decision support system. "
    "The output is intended to assist qualified healthcare professionals and "
    "must not be used as a standalone diagnostic conclusion."
)


# ----------------------------
# Chart 1: Bar Chart
# ----------------------------
def prediction_bar_chart(predictions):
    drawing = Drawing(420, 200)

    chart = VerticalBarChart()
    chart.x = 40
    chart.y = 40
    chart.height = 110
    chart.width = 320

    chart.data = [[p[1] * 100 for p in predictions]]
    chart.categoryAxis.categoryNames = [p[0] for p in predictions]

    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 100
    chart.valueAxis.valueStep = 20

    chart.bars[0].fillColor = colors.HexColor("#2563eb")

    drawing.add(chart)
    return drawing


# ----------------------------
# Chart 2: Pie Chart
# ----------------------------
def prediction_pie_chart(predictions):
    drawing = Drawing(300, 220)

    pie = Pie()
    pie.x = 80
    pie.y = 20
    pie.width = 160
    pie.height = 160

    pie.data = [p[1] * 100 for p in predictions]
    pie.labels = [p[0] for p in predictions]

    pie.slices.strokeWidth = 0.5
    pie.slices.popout = 3

    colors_list = [
        colors.HexColor("#ef4444"),
        colors.HexColor("#f59e0b"),
        colors.HexColor("#10b981"),
        colors.HexColor("#3b82f6"),
        colors.HexColor("#8b5cf6"),
    ]

    for i, c in enumerate(colors_list[:len(predictions)]):
        pie.slices[i].fillColor = c

    drawing.add(pie)
    return drawing


# ----------------------------
# Main PDF Generator
# ----------------------------
def generate_pdf(
    pdf_path,
    patient_id,
    study_id,
    view,
    predictions,
    explanation_text,
    heatmap_path,
    original_image_path,
    quality_score,
    model_version="ResNet50-v1"
):
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    elements = []

    # ----------------------------
    # Header
    # ----------------------------
    elements.append(Paragraph("Chest X-ray AI Radiology Report", TITLE_STYLE))
    elements.append(Spacer(1, 14))

    elements.append(Paragraph(
        f"<b>Patient ID:</b> {patient_id}<br/>"
        f"<b>Study ID:</b> {study_id}<br/>"
        f"<b>Projection View:</b> {view}",
        STYLES["Normal"]
    ))
    elements.append(Spacer(1, 16))

    # ----------------------------
    # Predicted Findings Table
    # ----------------------------
    elements.append(Paragraph("<b>Predicted Radiographic Findings</b>", STYLES["Heading2"]))

    table_data = [["Finding", "Model Probability (%)"]]
    for label, prob in predictions:
        table_data.append([label, f"{prob * 100:.1f}"])

    table = Table(table_data, colWidths=[9 * cm, 3 * cm])
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.75, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
    ]))

    elements.append(table)
    elements.append(Spacer(1, 16))

    # ----------------------------
    # Charts Section
    # ----------------------------
    elements.append(Paragraph("<b>Prediction Confidence Analysis</b>", STYLES["Heading2"]))

    elements.append(Paragraph(
        "The following visualizations summarize model confidence across the predicted findings.",
        STYLES["Normal"]
    ))
    elements.append(Spacer(1, 10))

    elements.append(prediction_bar_chart(predictions))
    elements.append(Spacer(1, 12))

    elements.append(prediction_pie_chart(predictions))
    elements.append(Spacer(1, 16))

    # ----------------------------
    # AI Explanation
    # ----------------------------
    elements.append(Paragraph("<b>AI Explanation</b>", STYLES["Heading2"]))
    elements.append(Paragraph(explanation_text, STYLES["Normal"]))
    elements.append(Spacer(1, 14))

    # ----------------------------
    # Visual Evidence
    # ----------------------------
    if os.path.exists(original_image_path) and os.path.exists(heatmap_path):
        elements.append(Paragraph("<b>Visual Evidence</b>", STYLES["Heading2"]))

        img_table = Table([
            [
                Image(original_image_path, 6 * cm, 6 * cm),
                Image(heatmap_path, 6 * cm, 6 * cm)
            ],
            ["Original Chest X-ray", "AI Attention Heatmap"]
        ])

        img_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]))

        elements.append(img_table)
        elements.append(Spacer(1, 16))

    # ----------------------------
    # Clinical Interpretation
    # ----------------------------
    elements.append(Paragraph("<b>Clinical Interpretation</b>", STYLES["Heading2"]))
    elements.append(Paragraph(
        "Higher probability values indicate stronger model confidence. "
        "Findings above moderate confidence thresholds warrant closer clinical correlation. "
        "Multiple findings may coexist in a single study.",
        STYLES["Normal"]
    ))

    elements.append(Spacer(1, 12))

    # ----------------------------
    # Quality & Limitations
    # ----------------------------
    elements.append(Paragraph("<b>Explanation Quality Score</b>", STYLES["Heading2"]))
    elements.append(Paragraph(
        f"The explainability confidence score for this study is <b>{quality_score:.2f}</b>.",
        STYLES["Normal"]
    ))

    elements.append(Spacer(1, 12))

    elements.append(Paragraph("<b>Limitations</b>", STYLES["Heading2"]))
    elements.append(Paragraph(
        "This AI system may be affected by imaging artifacts, projection variations, "
        "and limited clinical context. It is not intended to replace expert radiologist review.",
        STYLES["Normal"]
    ))

    elements.append(Spacer(1, 14))

    # ----------------------------
    # Footer
    # ----------------------------
    elements.append(
        Paragraph(
            f"<b>Model Version:</b> {model_version}<br/><br/>{DISCLAIMER}",
            STYLES["Normal"]
        )
    )

    doc.build(elements)
