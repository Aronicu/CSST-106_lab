import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

NAVY = RGBColor(0x1B, 0x36, 0x5D)
ACCENT = RGBColor(0x2C, 0x52, 0x82)
SLATE = RGBColor(0x4B, 0x55, 0x63)
BODY = RGBColor(0x1F, 0x29, 0x37)


def set_run(run, size=10.5, color=BODY, bold=False, italic=False):
    run.font.name = "Calibri"
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.bold = bold
    run.italic = italic


def add_p(doc, text="", size=10.5, color=BODY, bold=False, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=4):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    if text:
        r = p.add_run(text)
        set_run(r, size=size, color=color, bold=bold)
    return p


def style_table(tbl, header_bg="1B365D", stripe_bg="F8FAFC"):
    tbl.style = "Table Grid"
    for r_idx, row in enumerate(tbl.rows):
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            if r_idx == 0:
                tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{header_bg}"/>'))
                for p in cell.paragraphs:
                    for r in p.runs:
                        set_run(r, size=9.5, color=RGBColor(0xFF, 0xFF, 0xFF), bold=True)
            else:
                if r_idx % 2 == 0:
                    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{stripe_bg}"/>'))
                for p in cell.paragraphs:
                    for r in p.runs:
                        set_run(r, size=9.5, color=BODY, bold=False)


def add_page_number_fields(run):
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def main():
    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.top_margin = Inches(1.0)
    sec.bottom_margin = Inches(1.0)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)

    hdr = sec.header
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for line, b in [
        ("Republic of the Philippines\n", False),
        ("Laguna State Polytechnic University\n", True),
        ("Province of Laguna", False),
    ]:
        r = hp.add_run(line)
        set_run(r, size=9.0, color=SLATE, bold=b)

    ftr = sec.footer
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run("CSST106 — Laboratory Exercise No. 7   |   Page ")
    set_run(r1, size=9.0, color=SLATE)
    r_pg = fp.add_run()
    set_run(r_pg, size=9.0, color=SLATE)
    add_page_number_fields(r_pg)

    add_p(doc, "College of Computer Studies", size=12.0, color=ACCENT, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    add_p(doc, "Laboratory Exercise No. 7 — Laboratory Report", size=16.0, color=NAVY, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    add_p(doc, "Laboratory Activity: Image Segmentation Techniques", size=11.5, color=SLATE, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)

    meta_tbl = doc.add_table(rows=3, cols=4)
    meta = [
        ["Topic:", "Segmentation Techniques", "Week No.:", "13"],
        ["Course Code:", "CSST106", "Term:", "1st Semester"],
        ["Course Title:", "Computer Vision and Perception", "Academic Year:", "2026-2027"],
    ]
    for r_idx, row in enumerate(meta):
        for c_idx, val in enumerate(row):
            meta_tbl.cell(r_idx, c_idx).text = val
    style_table(meta_tbl, header_bg="1B365D")
    add_p(doc, "", space_after=6)

    add_p(doc, "1. Learning Objectives", size=13.0, color=NAVY, bold=True, space_after=4)
    add_p(doc, "Upon completing Laboratory Exercise No. 7, the student is expected to:", size=10.5, color=BODY, space_after=4)
    for obj in [
        "•  Objective 1 — Thresholding Segmentation: Apply global (Otsu) and adaptive Gaussian thresholding under non-uniform illumination.",
        "•  Objective 2 — Region-Based Segmentation: Implement BFS region growing from seed points and Watershed segmentation for touching objects.",
        "•  Objective 3 — Edge-Based Segmentation: Use Canny edge detection and closed contour extraction to delineate object boundaries.",
        "•  Objective 4 — Semantic Segmentation: Perform pixel-level class labeling using a pre-trained DeepLabV3-ResNet50 model and compare all methods quantitatively (IoU, runtime) and qualitatively.",
    ]:
        add_p(doc, obj, size=10.5, color=ACCENT, space_after=2)

    add_p(doc, "2. Materials and Software", size=13.0, color=NAVY, bold=True, space_after=4)
    mat_tbl = doc.add_table(rows=5, cols=3)
    mat_rows = [
        ["Component / Asset", "Verified Version / Specification", "Role in Experiment"],
        ["OpenCV (cv2)", "5.0.0", "Thresholding, Watershed, Canny, Contours"],
        ["NumPy & Matplotlib", "NumPy 2.5.4, Matplotlib 3.11.2", "Array operations, IoU metrics, figure generation"],
        ["PyTorch & TorchVision", "2.15.0+cpu / 0.29.2+cpu", "Pre-trained DeepLabV3-ResNet50 inference"],
        ["Pillow (PIL)", "13.0.0", "Image loading and preprocessing"],
    ]
    for r_idx, row in enumerate(mat_rows):
        for c_idx, val in enumerate(row):
            mat_tbl.cell(r_idx, c_idx).text = val
    style_table(mat_tbl)
    add_p(doc, "", space_after=6)

    add_p(doc, "3. Implementation and Results", size=13.0, color=NAVY, bold=True, space_after=4)

    add_p(doc, "3.1 Thresholding Segmentation (Otsu & Adaptive)", size=11.5, color=ACCENT, bold=True, space_after=2)
    add_p(doc, "Global thresholding (Otsu's method) computes a single optimal threshold across the entire image, whereas Adaptive Gaussian thresholding computes local thresholds for each pixel neighborhood. On a synthetic grayscale image with a strong left-to-right illumination gradient, Otsu achieved IoU = 0.308 (3.45 ms) while Adaptive Gaussian achieved IoU = 0.352 (1.90 ms), better preserving foreground objects under uneven lighting.", size=10.5, color=BODY, space_after=4)
    doc.add_picture("lab07_segmentation/outputs/01_thresholding_comparison.png", width=Inches(6.2))
    add_p(doc, "", space_after=4)

    add_p(doc, "3.2 Region-Based Segmentation (Region Growing & Watershed)", size=11.5, color=ACCENT, bold=True, space_after=2)
    add_p(doc, "Region Growing expands from user-defined seed points using a BFS intensity-similarity criterion (|I(p) - I(seed)| <= 25), achieving IoU = 1.000 (36.89 ms) on the test image. The Watershed algorithm uses distance transform markers to separate touching objects, achieving IoU = 0.981 (3.23 ms) and cleanly delineating object boundaries.", size=10.5, color=BODY, space_after=4)
    doc.add_picture("lab07_segmentation/outputs/02_region_based_segmentation.png", width=Inches(6.2))
    add_p(doc, "", space_after=4)

    add_p(doc, "3.3 Edge-Based Segmentation (Canny + Contours)", size=11.5, color=ACCENT, bold=True, space_after=2)
    add_p(doc, "Gaussian smoothing followed by Canny edge detection (thresholds 50 and 150), morphological closing, and external contour filling (cv2.findContours) produced a segmentation mask with IoU = 0.982 (1.18 ms). Edge-based segmentation is fast and sharp on high-contrast boundaries, but sensitive to noise and broken edges.", size=10.5, color=BODY, space_after=4)
    doc.add_picture("lab07_segmentation/outputs/03_edge_based_segmentation.png", width=Inches(6.2))
    add_p(doc, "", space_after=4)

    add_p(doc, "3.4 Semantic Segmentation (DeepLabV3-ResNet50)", size=11.5, color=ACCENT, bold=True, space_after=2)
    add_p(doc, "Using TorchVision's pre-trained DeepLabV3-ResNet50 (COCO/PASCAL VOC weights) on a natural scene (deeplab1.png), the model performed pixel-level classification in 1997.1 ms on CPU, accurately identifying the classes: __background__, person, and sheep.", size=10.5, color=BODY, space_after=4)
    doc.add_picture("lab07_segmentation/outputs/04_semantic_segmentation_deeplabv3.png", width=Inches(6.2))
    add_p(doc, "", space_after=4)

    add_p(doc, "4. Quantitative and Qualitative Analysis", size=13.0, color=NAVY, bold=True, space_after=4)
    comp_tbl = doc.add_table(rows=6, cols=4)
    rows_data = [
        ["Method", "IoU Score", "Runtime (ms)", "Best Use Case"],
        ["Otsu Global Thresholding", "0.308", "3.45", "Uniformly lit, high-contrast images"],
        ["Adaptive Gaussian Thresholding", "0.352", "1.90", "Non-uniform illumination"],
        ["Region Growing (BFS)", "1.000", "36.89", "Homogeneous regions with known seeds"],
        ["Watershed Algorithm", "0.981", "3.23", "Separating touching/overlapping objects"],
        ["Canny + Closed Contours", "0.982", "1.18", "Clean, well-defined object boundaries"],
    ]
    for r_idx, row in enumerate(rows_data):
        for c_idx, val in enumerate(row):
            comp_tbl.cell(r_idx, c_idx).text = val
    style_table(comp_tbl)
    add_p(doc, "Semantic segmentation (DeepLabV3-ResNet50) required 1997.1 ms on CPU—orders of magnitude slower than classical OpenCV methods—but provides rich, class-aware scene understanding that classical intensity/edge methods cannot achieve on complex natural scenes.", size=10.5, color=BODY, space_after=6)

    add_p(doc, "5. Lab Question", size=13.0, color=NAVY, bold=True, space_after=4)
    add_p(doc, "Question: Explain the differences between thresholding, region-based, edge-based, and semantic segmentation techniques. Provide one advantage and one limitation for each method.", size=10.5, color=NAVY, bold=True, space_after=4)
    for qa in [
        "•  Thresholding: Partitions pixels based on intensity values relative to a global or local threshold. Advantage: Extremely fast and simple to implement. Limitation: Fails when foreground and background intensities overlap or under uneven lighting.",
        "•  Region-Based (Region Growing / Watershed): Groups neighboring pixels with similar properties or separates basins via topological markers. Advantage: Produces connected regions and can separate touching objects (Watershed). Limitation: Sensitive to seed placement and prone to over-segmentation on textured images.",
        "•  Edge-Based (Canny + Contours): Detects intensity discontinuities to form object boundaries. Advantage: Captures sharp, precise object borders with low computational cost. Limitation: Sensitive to noise and struggles when edges are broken or low-contrast.",
        "•  Semantic Segmentation (DeepLabV3): Uses deep convolutional neural networks to assign a semantic class label to every pixel. Advantage: Understands high-level context and handles complex natural scenes. Limitation: High computational cost and requires large labeled datasets for training.",
    ]:
        add_p(doc, qa, size=10.5, color=BODY, space_after=3)

    add_p(doc, "6. Conclusion", size=13.0, color=NAVY, bold=True, space_after=4)
    add_p(doc, "In this laboratory activity, we implemented and compared four image segmentation paradigms. Classical methods (thresholding, region-based, and edge-based) run in milliseconds and excel on controlled or high-contrast images, whereas deep learning semantic segmentation (DeepLabV3) delivers class-level scene understanding on complex natural images at a higher computational cost.", size=10.5, color=BODY, space_after=4)

    doc.save("reports/CSST106_Lab_Experiment_07_Report.docx")
    print("Rebuilt Report 07 docx")


if __name__ == "__main__":
    main()
