"""
Rebuild reports/CSST106_Lab_Experiment_06_Report.docx matching the exact visual design,
header/footer, fonts, colors, margins, and table styling of Report 05.
"""

from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

NAVY = RGBColor(0x1B, 0x36, 0x5D)
BLUE = RGBColor(0x2C, 0x52, 0x82)
GRAY = RGBColor(0x4B, 0x55, 0x63)
BODY = RGBColor(0x1F, 0x29, 0x37)


def clear_body(doc: docx.Document):
    body = doc._body._body
    for child in list(body):
        if not child.tag.endswith("sectPr"):
            body.remove(child)


def update_footer_text(doc: docx.Document):
    for p in doc.sections[0].footer.paragraphs:
        for r in p.runs:
            if "Laboratory Exercise No. 5" in r.text:
                r.text = r.text.replace("Laboratory Exercise No. 5", "Laboratory Exercise No. 6")


def add_styled_para(doc, text, size=10.5, bold=False, color=BODY, font="Calibri", space_after=6, align=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    if align is not None:
        p.alignment = align
    r = p.add_run(text)
    r.font.name = font
    r.font.size = Pt(size)
    r.bold = bold
    r.font.color.rgb = color
    return p


def add_bullet(doc, lead, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.left_indent = Inches(0.25)
    r1 = p.add_run(f"•  {lead}: ")
    r1.font.name = "Calibri"
    r1.font.size = Pt(10.5)
    r1.bold = True
    r1.font.color.rgb = BLUE
    r2 = p.add_run(text)
    r2.font.name = "Calibri"
    r2.font.size = Pt(10.5)
    r2.font.color.rgb = BODY
    return p


def add_code_block(doc, caption, code):
    add_styled_para(doc, caption, size=9.5, bold=True, color=BLUE, space_after=2)
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.2)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(code.strip())
    r.font.name = "Consolas"
    r.font.size = Pt(8.5)
    r.font.color.rgb = BODY


def shade_cell(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def add_styled_table(doc, headers, rows):
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        shade_cell(cell, "1B365D")
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(h)
        r.font.name = "Calibri"
        r.font.size = Pt(10)
        r.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for i, row in enumerate(rows):
        bg = "F3F6FA" if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row):
            cell = table.rows[i + 1].cells[j]
            shade_cell(cell, bg)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(9.5)
            r.font.color.rgb = BODY
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_figure(doc, img_path: Path, caption: str, width_in=4.8):
    if img_path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(str(img_path), width=Inches(width_in))
        add_styled_para(doc, caption, size=9.0, bold=False, color=GRAY, space_after=8, align=WD_ALIGN_PARAGRAPH.CENTER)


def main():
    doc = docx.Document("reports/CSST106_Lab_Experiment_05_Report.docx")
    clear_body(doc)
    update_footer_text(doc)

    # Title Block
    add_styled_para(doc, "College of Computer Studies", size=12, bold=True, color=BLUE, space_after=2)
    add_styled_para(doc, "Laboratory Exercise No. 6 — Laboratory Report", size=16, bold=True, color=NAVY, space_after=2)
    add_styled_para(doc, "Laboratory Activity: Object Detection with YOLOv11 / YOLOv8", size=11.5, bold=False, color=GRAY, space_after=10)

    # 1. Learning Objectives
    add_styled_para(doc, "1. Learning Objectives", size=13, bold=True, color=NAVY, space_after=4)
    add_styled_para(doc, "Upon completing Laboratory Exercise No. 6, the student is expected to:", size=10.5, color=BODY, space_after=4)
    add_bullet(doc, "Objective 1 — Pre-trained Inference", "Run real-time/image object detection using a pre-trained YOLOv11n model.")
    add_bullet(doc, "Objective 2 — Custom Dataset Preparation", "Organize images and normalized bounding-box labels in standard YOLO format with data.yaml.")
    add_bullet(doc, "Objective 3 — Model Training & Fine-tuning", "Train and fine-tune YOLOv11n on a custom multi-class dataset.")
    add_bullet(doc, "Objective 4 — Evaluation & Interpretation", "Evaluate trained weights using Precision, Recall, mAP50, and mAP50-95, and run inference on unseen images.")

    # 2. Materials and Environment
    add_styled_para(doc, "2. Materials, Software Environment, and Dataset", size=13, bold=True, color=NAVY, space_after=4)
    add_styled_para(
        doc,
        "All experiments were executed reproducibly using lab06_yolov8_object_detection/yolo_object_detection.py "
        "with Ultralytics 8.4.215, OpenCV 5.0.0, and PyTorch 2.15.0+cpu on Windows.",
        size=10.5, color=BODY, space_after=6
    )

    # 3. Implementation and Results
    add_styled_para(doc, "3. Laboratory Tasks Implementation and Experimental Results", size=13, bold=True, color=NAVY, space_after=4)

    # Part 1
    add_styled_para(doc, "3.1 Part 1 — Pre-trained Object Detection using YOLOv11n", size=11.5, bold=True, color=BLUE, space_after=3)
    add_styled_para(
        doc,
        "We loaded the pre-trained yolo11n.pt model and ran inference on bus.jpg. The model detected 5 objects "
        "with high confidence: bus (0.94), person (0.89), person (0.88), person (0.86), and person (0.62).",
        size=10.5, color=BODY, space_after=4
    )
    add_code_block(
        doc,
        "Code Snippet 1 — Pre-trained YOLOv11n Inference (yolo_object_detection.py)",
        "model = YOLO(str(BASE_DIR / 'yolo11n.pt'))\nresults = model.predict(source='https://ultralytics.com/images/bus.jpg', conf=0.25)"
    )
    add_figure(doc, Path("lab06_yolov8_object_detection/outputs/part1_pretrained_bus.jpg"), "Figure 1: Pre-trained YOLOv11n detections on bus.jpg.", width_in=4.2)

    # Part 2
    add_styled_para(doc, "3.2 Part 2 — Preparing a Custom Dataset for Training", size=11.5, bold=True, color=BLUE, space_after=3)
    add_styled_para(
        doc,
        "A custom dataset of 40 images (30 training, 10 validation) with 3 geometric classes (circle, rectangle, triangle) "
        "was generated in standard YOLO directory structure (dataset/images/{train,val}, dataset/labels/{train,val}). "
        "Each label .txt file stores normalized coordinates: class_id x_center y_center width height.",
        size=10.5, color=BODY, space_after=4
    )
    add_code_block(
        doc,
        "Code Snippet 2 — Dataset Configuration (data.yaml)",
        "train: images/train\nval: images/val\nnc: 3\nnames: ['circle', 'rectangle', 'triangle']"
    )

    # Part 3
    add_styled_para(doc, "3.3 Part 3 — Training YOLOv11n on the Custom Dataset", size=11.5, bold=True, color=BLUE, space_after=3)
    add_styled_para(
        doc,
        "The yolo11n.pt model was fine-tuned for 15 epochs (imgsz=320, batch=8) on CPU, completing in 0.010 hours "
        "and saving the best weights to lab06_yolov8_object_detection/runs/detect/train/weights/best.pt.",
        size=10.5, color=BODY, space_after=4
    )
    add_figure(doc, Path("lab06_yolov8_object_detection/runs/detect/train/results.png"), "Figure 2: YOLOv11n training loss and validation metric curves over 15 epochs.", width_in=5.2)

    # Part 4
    add_styled_para(doc, "3.4 Part 4 — Evaluating and Using the Trained Model", size=11.5, bold=True, color=BLUE, space_after=3)
    add_styled_para(doc, "Validation of best.pt on the 10-image validation set (31 instances) achieved the following metrics:", size=10.5, color=BODY, space_after=4)
    add_styled_table(
        doc,
        ["Metric", "Value"],
        [
            ["mAP50", "0.9688"],
            ["mAP50-95", "0.8278"],
            ["Precision", "0.9879"],
            ["Recall", "0.9273"],
        ]
    )
    add_figure(doc, Path("lab06_yolov8_object_detection/outputs/part4_prediction_1.jpg"), "Figure 3: Inference on unseen test image 1 — rectangle (1.00), rectangle (1.00), circle (0.99).", width_in=3.0)
    add_figure(doc, Path("lab06_yolov8_object_detection/outputs/part4_prediction_2.jpg"), "Figure 4: Inference on unseen test image 2 — triangle (0.99), triangle (0.98), triangle (0.97).", width_in=3.0)

    # 4. Question & Answer
    add_styled_para(doc, "4. Question & Answer", size=13, bold=True, color=NAVY, space_after=4)
    add_styled_para(
        doc,
        "Question: What is object detection in computer vision, and how does it differ from image classification? "
        "Explain your answer using a real-world example.",
        size=10.5, bold=True, color=BLUE, space_after=4
    )
    add_styled_para(
        doc,
        "Answer: Image classification assigns a single class label to an entire image (e.g., predicting that a photo "
        "contains a car), without indicating where the object is located or how many objects are present. "
        "Object detection, on the other hand, both classifies and localizes multiple objects within an image by "
        "predicting bounding boxes (coordinates) and class labels with confidence scores for each detected instance. "
        "For example, in an autonomous driving system, image classification could only tell the car that there is a "
        "pedestrian somewhere in the frame, whereas object detection identifies the exact bounding boxes of every "
        "pedestrian, traffic light, and nearby vehicle so the vehicle can navigate safely.",
        size=10.5, color=BODY, space_after=6
    )

    # 5. References
    add_styled_para(doc, "5. References", size=13, bold=True, color=NAVY, space_after=4)
    add_styled_para(doc, "1. https://www.geeksforgeeks.org/machine-learning/object-detection-using-YOLOv11/", size=10, color=BODY, space_after=2)
    add_styled_para(doc, "2. https://www.youtube.com/watch?v=r0RspiLG260&t=975s", size=10, color=BODY, space_after=2)
    add_styled_para(doc, "3. https://www.youtube.com/watch?v=wuZtUMEiKWY&t=912s", size=10, color=BODY, space_after=2)

    out_docx = Path("reports/CSST106_Lab_Experiment_06_Report.docx")
    doc.save(str(out_docx))
    print("Saved styled report:", out_docx)


if __name__ == "__main__":
    main()
