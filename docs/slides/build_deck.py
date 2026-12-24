"""Build the expanded 18-slide editable 16:9 PowerPoint deck explaining `toho` (BW-OT),
its worked DataFrame-to-harmonization walkthrough, how ComBat and PCNtoolkit correct features,
detailed extensions, pre-trained vs. fit-from-scratch workflows, and sample-size requirements.
"""

from __future__ import annotations

import pathlib
from typing import Any

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# ---------------------------------------------------------------------------
# Universal Color Grammar (exact match to make_figures.py & make_extra_figures.py)
# ---------------------------------------------------------------------------
C_A = RGBColor(0x25, 0x63, 0xEB)          # Site A (Cobalt Blue)
C_B = RGBColor(0xEA, 0x58, 0x0C)          # Site B (Vermilion Orange)
C_C = RGBColor(0x0D, 0x94, 0x88)          # Site C (Emerald Teal)
C_BIO = RGBColor(0x7C, 0x3A, 0xED)        # Biology C*beta (Royal Purple)
C_BARY = RGBColor(0xB4, 0x53, 0x09)       # Barycenter B (Deep Amber/Gold)
C_SUBJ = RGBColor(0xDB, 0x27, 0x77)       # Tracked Subject i* (Magenta)

C_INK = RGBColor(0x0F, 0x17, 0x2A)
C_BODY = RGBColor(0x33, 0x41, 0x55)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_LINE = RGBColor(0xCB, 0xD5, 0xE1)
C_CARD = RGBColor(0xF8, 0xFA, 0xFC)
C_CARD_WARM = RGBColor(0xFF, 0xFB, 0xEB)
C_CARD_BIO = RGBColor(0xF5, 0xF3, 0xFF)
C_CARD_BLUE = RGBColor(0xEF, 0xF6, 0xFF)
C_CARD_TEAL = RGBColor(0xF0, 0xFD, 0xFA)
C_CARD_PINK = RGBColor(0xFD, 0xF2, 0xF8)
C_CARD_RED = RGBColor(0xFE, 0xF2, 0xF2)
C_RED = RGBColor(0xDC, 0x26, 0x26)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_MAIN = "Calibri"
FONT_MATH = "DejaVu Sans"
FONT_CODE = "Consolas"

SLIDES_DIR = pathlib.Path(__file__).resolve().parent
FIG_DIR = SLIDES_DIR / "figs"
OUT_PPTX = SLIDES_DIR.parent / "toho_bwot_overview.pptx"

RunSpec = tuple[str, RGBColor, bool, float | None, str | None, int | None]


# ---------------------------------------------------------------------------
# Reusable Primitives
# ---------------------------------------------------------------------------
def set_slide_bg(slide: Any, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    *,
    fill: RGBColor = C_CARD,
    border: RGBColor | None = C_LINE,
    border_pt: float = 1.0,
    rounded: bool = True,
) -> Any:
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        shp.adjustments[0] = 0.05
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if border is not None:
        shp.line.color.rgb = border
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_rich_runs(
    p: Any,
    runs: list[RunSpec],
    *,
    default_size: float = 13.5,
    default_font: str = FONT_MAIN,
) -> None:
    for text, color, bold, sz, fnt, baseline in runs:
        run = p.add_run()
        run.text = text
        run.font.color.rgb = color
        run.font.bold = bold
        run.font.size = Pt(sz if sz is not None else default_size)
        run.font.name = fnt if fnt is not None else default_font
        if baseline is not None:
            run._r.get_or_add_rPr().set("baseline", str(baseline))


def add_textbox(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    paragraphs: list[tuple[list[RunSpec], Any, float]],
    *,
    valign: Any = MSO_ANCHOR.TOP,
    margin_in: float = 0.05,
) -> Any:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_in)
    tf.margin_right = Inches(margin_in)
    tf.margin_top = Inches(margin_in * 0.7)
    tf.margin_bottom = Inches(margin_in * 0.7)
    for idx, (runs, align, space_after) in enumerate(paragraphs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        add_rich_runs(p, runs)
    return tb


def r(
    text: str,
    color: RGBColor = C_INK,
    bold: bool = False,
    size: float | None = None,
    font: str | None = None,
    baseline: int | None = None,
) -> RunSpec:
    return (text, color, bold, size, font, baseline)


def sub(text: str, color: RGBColor = C_INK, bold: bool = True, size: float = 13.5, font: str = FONT_MATH) -> RunSpec:
    return (text, color, bold, size, font, -25000)


def sup(text: str, color: RGBColor = C_INK, bold: bool = True, size: float = 13.5, font: str = FONT_MATH) -> RunSpec:
    return (text, color, bold, size, font, 32000)


def add_header(
    slide: Any,
    kicker: str,
    title: str,
    slide_num: int,
    total_slides: int,
    *,
    show_legend: bool = True,
) -> None:
    set_slide_bg(slide, C_WHITE)
    add_rect(slide, 0.0, 0.0, 13.333, 0.07, fill=C_A, border=None, rounded=False)
    add_textbox(
        slide, 0.55, 0.17, 9.5, 0.28, [([r(kicker.upper(), C_A, True, 10.2)], PP_ALIGN.LEFT, 0)], margin_in=0.0
    )
    add_textbox(
        slide, 0.55, 0.42, 12.23, 0.52, [([r(title, C_INK, True, 23.0)], PP_ALIGN.LEFT, 0)], margin_in=0.0
    )
    add_rect(slide, 0.55, 0.99, 12.23, 0.015, fill=C_LINE, border=None, rounded=False)
    if show_legend:
        legend_runs = [
            r("Color key:  ", C_MUTED, True, 9.5),
            r("● Site A   ", C_A, True, 9.5),
            r("● Site B   ", C_B, True, 9.5),
            r("● Site C   ", C_C, True, 9.5),
            r("● Biology (C·β̂)   ", C_BIO, True, 9.5),
            r("◆ Barycenter (B)   ", C_BARY, True, 9.5),
            r("★ Subject i*", C_SUBJ, True, 9.5),
        ]
        add_textbox(slide, 0.55, 7.09, 10.6, 0.28, [(legend_runs, PP_ALIGN.LEFT, 0)], margin_in=0.0)
    add_textbox(
        slide, 11.55, 7.09, 1.23, 0.28, [([r(f"{slide_num} / {total_slides}", C_MUTED, False, 10.0)], PP_ALIGN.RIGHT, 0)], margin_in=0.0
    )


def add_equation_card(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    label: str,
    eq_lines: list[list[RunSpec]],
    *,
    notes: list[list[RunSpec]] | None = None,
    fill: RGBColor = C_CARD,
    border: RGBColor = C_LINE,
    label_color: RGBColor = C_MUTED,
) -> None:
    add_rect(slide, left, top, width, height, fill=fill, border=border, border_pt=1.2)
    paras: list[tuple[list[RunSpec], Any, float]] = [
        ([r(label.upper(), label_color, True, 9.2)], PP_ALIGN.LEFT, 4)
    ]
    for line in eq_lines:
        paras.append((line, PP_ALIGN.CENTER, 4))
    if notes:
        for nline in notes:
            paras.append((nline, PP_ALIGN.LEFT, 3))
    add_textbox(slide, left + 0.14, top + 0.06, width - 0.28, height - 0.12, paras, valign=MSO_ANCHOR.MIDDLE)


def add_bullet_card(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    heading: str,
    bullets: list[list[RunSpec]],
    *,
    fill: RGBColor = C_CARD,
    border: RGBColor = C_LINE,
    heading_color: RGBColor = C_INK,
    body_size: float = 12.2,
) -> None:
    add_rect(slide, left, top, width, height, fill=fill, border=border, border_pt=1.0)
    paras: list[tuple[list[RunSpec], Any, float]] = [
        ([r(heading, heading_color, True, 13.2)], PP_ALIGN.LEFT, 6)
    ]
    for b_runs in bullets:
        prefixed: list[RunSpec] = [r("▸  ", heading_color, True, body_size)] + [
            (t, c, b, s if s is not None else body_size, f, bl) for (t, c, b, s, f, bl) in b_runs
        ]
        paras.append((prefixed, PP_ALIGN.LEFT, 5.5))
    add_textbox(slide, left + 0.14, top + 0.10, width - 0.28, height - 0.18, paras)


def add_pic_fit(slide: Any, img_path: pathlib.Path, left: float, top: float, max_w: float, max_h: float) -> Any:
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = w_px / h_px
    box_aspect = max_w / max_h
    if aspect >= box_aspect:
        w = max_w
        h = max_w / aspect
    else:
        h = max_h
        w = max_h * aspect
    x = left + 0.5 * (max_w - w)
    y = top + 0.5 * (max_h - h)
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def style_cell(
    cell: Any,
    text_runs: list[RunSpec],
    *,
    fill: RGBColor | None = None,
    align: Any = PP_ALIGN.LEFT,
    margin_lr: float = 0.08,
    margin_tb: float = 0.05,
) -> None:
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Inches(margin_lr)
    cell.margin_right = Inches(margin_lr)
    cell.margin_top = Inches(margin_tb)
    cell.margin_bottom = Inches(margin_tb)
    p = cell.text_frame.paragraphs[0]
    p.alignment = align
    add_rich_runs(p, text_runs)


# ---------------------------------------------------------------------------
# Build All 18 Slides
# ---------------------------------------------------------------------------
def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total = 18

    # =========================================================================
    # SLIDE 1: Title Slide
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, C_CARD)
    add_rect(s1, 0.0, 0.0, 13.333, 0.14, fill=C_A, border=None, rounded=False)

    add_textbox(s1, 0.70, 0.95, 6.5, 0.38, [([r("METHODOLOGICAL & PRACTICAL GUIDE  •  TOHO", C_A, True, 12.0)], PP_ALIGN.LEFT, 0)], margin_in=0.0)
    add_textbox(
        s1, 0.70, 1.38, 6.5, 1.50,
        [([r("Harmonizing Multi-Site Data\nwith ", C_INK, True, 35.0), r("toho", C_A, True, 35.0)], PP_ALIGN.LEFT, 6)],
        margin_in=0.0,
    )
    add_textbox(
        s1, 0.70, 3.00, 6.35, 1.45,
        [(
            [
                r("From a merged multi-site DataFrame to ", C_BODY, False, 16.5),
                r("Bures-Wasserstein Optimal Transport (BW-OT)", C_BARY, True, 16.5),
                r(", contrasts with ", C_BODY, False, 16.5),
                r("ComBat", C_INK, True, 16.5),
                r(" & ", C_BODY, False, 16.5),
                r("PCNtoolkit", C_INK, True, 16.5),
                r(", modular extensions, and data requirements.", C_BODY, False, 16.5),
            ],
            PP_ALIGN.LEFT, 6,
        )],
        margin_in=0.0,
    )

    add_rect(s1, 0.70, 4.65, 6.25, 1.38, fill=C_WHITE, border=C_LINE, border_pt=1.1)
    add_textbox(
        s1, 0.86, 4.78, 5.95, 1.15,
        [
            ([r("Universal Color Map Used Across Every Figure & Equation", C_MUTED, True, 10.5)], PP_ALIGN.LEFT, 6),
            ([r("● Site A   ", C_A, True, 12.5), r("● Site B   ", C_B, True, 12.5), r("● Site C (small-N)", C_C, True, 12.5)], PP_ALIGN.LEFT, 4),
            ([r("● Biology (C·β̂)   ", C_BIO, True, 12.5), r("◆ Barycenter Target (B)   ", C_BARY, True, 12.5), r("★ Tracked Subject i*", C_SUBJ, True, 12.5)], PP_ALIGN.LEFT, 0),
        ],
    )
    add_pic_fit(s1, FIG_DIR / "fig01_hero.png", 7.15, 0.90, 5.75, 5.45)
    add_textbox(
        s1, 0.70, 6.85, 11.9, 0.35,
        [([r("toho (Transport-Optimal Harmonization Operator)  •  1. Worked Walkthrough   2. BW-OT Core   3. ComBat & PCNtoolkit   4. Extensions & Data Guide", C_MUTED, False, 10.2)], PP_ALIGN.LEFT, 0)],
        margin_in=0.0,
    )

    # =========================================================================
    # SLIDE 2: Worked Intro 1 — Starting From a Merged Multi-Site DataFrame
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(
        s2,
        "Worked Walkthrough (1 of 3)  •  What Goes Into toho?",
        "Start With One Merged Multi-Site DataFrame — No Pre-Trained Weights Needed",
        2, total,
    )

    # Color-coded sample merged DataFrame (native PPTX table)
    df_cols = ["subject_id", "site_id", "vendor", "age", "sex", "cnr (IQM)", "hipp_vol", "ent_thick", "wm_lesion"]
    df_rows = [
        ("sub_01", "Site A", "Siemens", "29", "F", "3.41", "4.05", "3.68", "0.00"),
        ("sub_02", "Site A", "Siemens", "67", "M", "3.12", "3.18", "3.04", "1.42"),
        ("★ sub_i*", "Site B", "Philips", "46", "F", "2.15", "6.05", "2.78", "0.35"),
        ("sub_84", "Site B", "Philips", "52", "M", "1.08", "19.4 (!)", "2.91", "0.88"),
        ("sub_151", "Site C", "GE", "38", "F", "2.74", "3.55", "2.41", "0.00"),
        ("sub_152", "Site C", "GE", "61", "M", "2.60", "3.12", "1.88", "3.95"),
    ]
    tbl_s2 = s2.shapes.add_table(len(df_rows) + 1, len(df_cols), Inches(0.55), Inches(1.18), Inches(12.23), Inches(2.95)).table
    w_s2 = [1.18, 1.05, 1.05, 0.72, 0.65, 1.18, 1.65, 2.35, 2.40]
    # Better balanced widths summing to 12.23
    w_s2 = [1.22, 1.12, 1.12, 0.78, 0.70, 1.35, 1.98, 1.98, 1.98]
    for j, w in enumerate(w_s2):
        tbl_s2.columns[j].width = Inches(w)

    # Header colors indicate column role!
    col_role_fills = [C_MUTED, C_BARY, C_BARY, C_BIO, C_BIO, C_B, C_INK, C_INK, C_INK]
    for j, cname in enumerate(df_cols):
        style_cell(tbl_s2.cell(0, j), [r(cname, C_WHITE, True, 11.2, FONT_CODE)], fill=col_role_fills[j], align=PP_ALIGN.CENTER)

    for i, rvals in enumerate(df_rows, start=1):
        site_v = rvals[1]
        is_star = rvals[0].startswith("★")
        scol = {"Site A": C_A, "Site B": C_B, "Site C": C_C}[site_v]
        base_bg = C_CARD_PINK if is_star else (C_WHITE if i % 2 == 1 else C_CARD)
        for j, val in enumerate(rvals):
            cell_bg = base_bg
            txt_col = C_SUBJ if is_star else C_BODY
            bold = is_star
            if j == 1:
                txt_col, bold = scol, True
            elif j in (3, 4):
                txt_col = C_BIO
            elif j == 6 and "(!)" in val:
                cell_bg, txt_col, bold = C_CARD_RED, C_RED, True
            elif j == 8 and val == "0.00":
                txt_col, bold = C_A, True
            style_cell(tbl_s2.cell(i, j), [r(val, txt_col, bold, 11.2, FONT_CODE if j >= 5 else FONT_MAIN)], fill=cell_bg, align=PP_ALIGN.CENTER)

    # Column-role legend strip right under the DataFrame
    add_textbox(
        s2, 0.55, 4.18, 12.23, 0.32,
        [(
            [
                r("Column roles:   ", C_MUTED, True, 10.5),
                r("■ Batch / Site IDs   ", C_BARY, True, 10.5),
                r("■ Protected Biology (covar_cols)   ", C_BIO, True, 10.5),
                r("■ Optional Acquisition IQM (nuisance_cols)   ", C_B, True, 10.5),
                r("■ Numeric Features to Harmonize (feature_cols)", C_INK, True, 10.5),
            ],
            PP_ALIGN.LEFT, 0,
        )],
        margin_in=0.0,
    )

    # Three crisp takeaway callout boxes below showing what toho sees in THIS DataFrame
    cards_s2 = [
        (
            "1. No Pre-Trained Weights Required",
            C_A, C_CARD_BLUE,
            [
                [r("Just merge your sites into one DataFrame ", C_BODY), r("and call ", C_BODY), r("fit_transform(df)", C_A, True, 11.5, FONT_CODE), r(".", C_BODY)],
                [r("Works on ANY numeric table — MRI volumes, dMRI FA/MD, fMRI connectivity, IQMs, radiomics, or lab panels.", C_BODY)],
            ],
        ),
        (
            "2. Real-World Messiness Inside This Table",
            C_RED, C_CARD_RED,
            [
                [r("QC spike (19.4): ", C_RED, True), r("A single failed FreeSurfer ROI in Site B would distort standard OLS/covariance.", C_BODY)],
                [r("Small-N Site C (n=15) & zeros (0.00): ", C_C, True), r("Zero-inflated lesions + sparse sites break naive whitening.", C_BODY)],
            ],
        ),
        (
            "3. What Happens Next Automatically?",
            C_BARY, C_CARD_WARM,
            [
                [r("toho inspects your training table during ", C_BODY), r(".fit()", C_BARY, True, 11.5, FONT_CODE), r(" and activates built-in guardrails automatically.", C_BODY)],
                [r("Next slide maps each data characteristic directly to the transformation that fixes it.", C_BODY)],
            ],
        ),
    ]
    cw, cgap = 3.88, 0.29
    for idx, (hd, col, bg, blts) in enumerate(cards_s2):
        add_bullet_card(s2, 0.55 + idx * (cw + cgap), 4.62, cw, 2.28, hd, blts, fill=bg, border=col, heading_color=col, body_size=11.4)

    # =========================================================================
    # SLIDE 3: Worked Intro 2 — Data Characteristics -> Automatic & Opt-In Operations
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(
        s3,
        "Worked Walkthrough (2 of 3)  •  From Data Diagnostics to Transformations",
        "\"My Merged DataFrame Has Characteristic X → toho Applies Correction Y\"",
        3, total,
        show_legend=False,
    )

    diag_headers = ["Observed Data Characteristic", "Mode", "Transformation Applied in toho", "Why It Matters"]
    diag_rows = [
        (
            "Shifted site means & rotated cross-ROI correlations (Site A / B / C)",
            "Always On",
            "Core 4-stage BW-OT (Ridge/spline Stage 1 + SPD Monge-Brenier map to Barycenter B)",
            "Removes both 1D site offsets AND multivariate correlation fingerprints",
            C_BARY, C_CARD_WARM,
        ),
        (
            "Small-N spoke site (e.g., Site C has n = 15 scans, P = 100 ROIs)",
            "Auto",
            "Double Covariance Shrinkage (blends site LW with global LW by α = n / max(2P, 12)) + skips quantile on small site",
            "Prevents singular covariance explosion out of sample",
            C_C, C_CARD_TEAL,
        ),
        (
            "Gross QC / segmentation spikes (e.g., 19.4 cm³ > 10 MAD in Site B)",
            "Auto\n(robust='auto')",
            "Two-tier Huber IRLS in Stage 1 & Huber-Mahalanobis weighted Ledoit-Wolf in Stage 3",
            "Stops 1–4% bad scans from corrupting β̂ or site maps; untouched on clean data",
            C_RED, C_CARD_RED,
        ),
        (
            "Skewed / heavy-tailed distributions AND site sample size n ≥ 25",
            "Auto\n(quantile_pre='auto')",
            "Empirical-Bayes Shrink-Quantile 1D Wasserstein-1 alignment before BW-OT",
            "Fixes nonlinear tail differences without small-N overfitting",
            C_A, C_CARD_BLUE,
        ),
        (
            "Age/Sex-dependent biological spread (lifespan variance fan)",
            "Opt-in\n(heteroscedastic=True)",
            "BW-OT-LS: whitens by smooth biological log-SD σ̂(C) before OT and restores after",
            "Preserves real biological heteroscedasticity (like ComBatLS, 50× faster)",
            C_BIO, C_CARD_BIO,
        ),
        (
            "Repeated visits / traveling subjects OR continuous scanner IQMs",
            "Opt-in\n(subject_col / nuisance_cols)",
            "Longitudinal LME (REML random intercepts/slopes) or FWL-orthogonalized IQM removal",
            "Preserves individual trajectories; removes drift even on unseen scanners",
            C_B, C_CARD,
        ),
        (
            "Strictly positive volumes / [0,1] FA / ≥0 lesions OR nested vendor→site",
            "Opt-in\n(domain_mode / site_col=[...])",
            "Bijective softplus/log/logit outer link warps; Hierarchical EB vendor→site ladder",
            "Guarantees zero impossible values & borrows covariance from known vendors",
            C_SUBJ, C_CARD_PINK,
        ),
    ]

    tbl_s3 = s3.shapes.add_table(len(diag_rows) + 1, 4, Inches(0.55), Inches(1.16), Inches(12.23), Inches(5.78)).table
    for j, w in enumerate([3.00, 2.30, 3.98, 2.95]):
        tbl_s3.columns[j].width = Inches(w)
    for j, htxt in enumerate(diag_headers):
        style_cell(tbl_s3.cell(0, j), [r(htxt, C_WHITE, True, 11.5)], fill=C_INK, align=PP_ALIGN.LEFT if j != 1 else PP_ALIGN.CENTER)

    for i, (char_t, mode_t, trans_t, why_t, accent, bg) in enumerate(diag_rows, start=1):
        row_bg = C_WHITE if i % 2 == 1 else C_CARD
        style_cell(tbl_s3.cell(i, 0), [r(char_t, C_INK, True, 10.5)], fill=row_bg)
        if "\n" in mode_t:
            m_top, m_flag = mode_t.split("\n", 1)
            m_runs = [r(m_top + "\n", accent, True, 10.2, FONT_MAIN), r(m_flag, accent, True, 9.0, FONT_CODE)]
        else:
            m_runs = [r(mode_t, accent, True, 10.2, FONT_MAIN)]
        style_cell(tbl_s3.cell(i, 1), m_runs, fill=bg, align=PP_ALIGN.CENTER, margin_lr=0.04)
        style_cell(tbl_s3.cell(i, 2), [r(trans_t, C_BODY, False, 10.4)], fill=row_bg)
        style_cell(tbl_s3.cell(i, 3), [r(why_t, C_MUTED, False, 10.4)], fill=row_bg)

    # =========================================================================
    # SLIDE 4: Worked Intro 3 — Our 2D Running Example
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(
        s4,
        "Worked Walkthrough (3 of 3)  •  Our 2D Running Example",
        "Zooming Into Two Correlated Features: Means, Marginals & Rotated Geometry",
        4, total,
    )
    add_pic_fit(s4, FIG_DIR / "fig02_problem.png", 0.45, 1.15, 7.65, 5.75)

    add_bullet_card(
        s4, 8.25, 1.20, 4.55, 3.30, "What Happens Across 3 Scanners?",
        [
            [r("Location & scale shifts: ", C_INK, True), r("Site A", C_A, True), r(", ", C_BODY), r("Site B", C_B, True), r(", and ", C_BODY), r("Site C", C_C, True), r(" have different means and spreads (visible in the 1D marginals).", C_BODY)],
            [r("Covariance rotation: ", C_INK, True), r("Site B", C_B, True), r(" tilts the joint relationship between Hippocampal Volume and Entorhinal Thickness.", C_BODY)],
            [r("Biological signal to protect: ", C_INK, True), r("True Age decline ", C_BIO, True), r("must survive untouched.", C_BODY)],
        ],
        body_size=12.2,
    )
    add_bullet_card(
        s4, 8.25, 4.68, 4.55, 2.15, "Follow One Observation: ★ Subject i*",
        [
            [r("Subject i* ", C_SUBJ, True), r("(age 46, scanned at ", C_BODY), r("Site B", C_B, True), r(") is pushed outward by Site B's shift and rotation.", C_BODY)],
            [r("We track ", C_BODY), r("★ Subject i* ", C_SUBJ, True), r("through every stage of ", C_BODY), r("BW-OT", C_BARY, True), r(", ", C_BODY), r("ComBat", C_INK, True), r(", and ", C_BODY), r("PCNtoolkit", C_INK, True), r(".", C_BODY)],
        ],
        fill=C_CARD_PINK, border=C_SUBJ, heading_color=C_SUBJ, body_size=12.0,
    )

    # =========================================================================
    # SLIDE 5: Core BW-OT Pipeline at a Glance
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(
        s5,
        "Core BW-OT Pipeline at a Glance",
        "Four Leakage-Free Stages Fit on Train, Applied Deterministically to Test",
        5, total,
    )
    stages = [
        (
            "STAGE 1", "Remove Protected Biology", C_BIO, C_CARD_BIO,
            [r("R", C_INK, True, 13.5, FONT_MATH), r(" = X − ", C_INK, False, 13.5, FONT_MATH), r("C·β̂", C_BIO, True, 13.5, FONT_MATH)],
            "Jointly fit site intercepts + biological covariates (e.g., Age splines); subtract biology so site alignment never erases real trends.",
        ),
        (
            "STAGE 2", "Double-Shrink Site Covariances", C_C, C_CARD,
            [r("Σ̃", C_C, True, 13.5, FONT_MATH), sub("s", C_C, True, 13.5), r(" = α", C_INK, False, 13.0, FONT_MATH), sub("s", C_INK, False, 13.0), r("Σ̂", C_C, True, 13.5, FONT_MATH), sub("s", C_C, True, 13.5), r(" + (1−α", C_MUTED, False, 12.2, FONT_MATH), sub("s", C_MUTED, False, 12.2), r(")Σ̂", C_MUTED, False, 12.2, FONT_MATH), sub("glob", C_MUTED, False, 11.8)],
            "Stabilize each site's P×P covariance with Ledoit-Wolf shrinkage + global blending so small-N sites (like Site C) stay well-conditioned.",
        ),
        (
            "STAGE 3", "Barycenter & Optimal Transport Map", C_BARY, C_CARD_WARM,
            [r("Z", C_INK, True, 13.5, FONT_MATH), sub("h", C_INK, True, 13.5), r(" = ", C_INK, False, 13.5, FONT_MATH), r("μ̄", C_BARY, True, 13.5, FONT_MATH), r(" + (Z − ", C_INK, False, 13.0, FONT_MATH), r("μ̂", C_B, True, 13.5, FONT_MATH), sub("s", C_B, True, 13.5), r(")", C_INK, False, 13.0, FONT_MATH), r("A", C_B, True, 13.5, FONT_MATH), sub("s", C_B, True, 13.5), sup("T", C_B, True, 13.5)],
            "Find the shared Bures-Wasserstein Barycenter B and apply each site's unique minimal-distortion SPD map Aₛ.",
        ),
        (
            "STAGE 4", "Restore Biology in Original Units", C_A, C_CARD_BLUE,
            [r("X", C_INK, True, 13.5, FONT_MATH), sub("h", C_INK, True, 13.5), r(" = Unscale(Z", C_INK, False, 12.5, FONT_MATH), sub("h", C_INK, False, 12.5), r(") + ", C_INK, False, 12.5, FONT_MATH), r("C·β̂", C_BIO, True, 13.5, FONT_MATH)],
            "Invert residual standardization and add back protected biological effects C·β̂ to return a clean table in original units.",
        ),
    ]
    card_w, gap, x0 = 2.82, 0.31, 0.55
    for idx, (tag, stitle, col, fill_c, eq_runs, desc) in enumerate(stages):
        cx = x0 + idx * (card_w + gap)
        add_rect(s5, cx, 1.35, card_w, 4.10, fill=fill_c, border=col, border_pt=1.6)
        add_rect(s5, cx, 1.35, card_w, 0.38, fill=col, border=None, rounded=False)
        add_textbox(s5, cx + 0.08, 1.38, card_w - 0.16, 0.32, [([r(tag, C_WHITE, True, 11.0)], PP_ALIGN.CENTER, 0)], margin_in=0.0)
        add_textbox(s5, cx + 0.12, 1.82, card_w - 0.24, 0.68, [([r(stitle, C_INK, True, 14.2)], PP_ALIGN.CENTER, 0)], margin_in=0.0)
        add_rect(s5, cx + 0.14, 2.58, card_w - 0.28, 0.68, fill=C_WHITE, border=C_LINE, border_pt=0.9)
        add_textbox(s5, cx + 0.16, 2.60, card_w - 0.32, 0.64, [(eq_runs, PP_ALIGN.CENTER, 0)], valign=MSO_ANCHOR.MIDDLE, margin_in=0.02)
        add_textbox(s5, cx + 0.14, 3.38, card_w - 0.28, 1.95, [([r(desc, C_BODY, False, 11.8)], PP_ALIGN.LEFT, 0)])
        if idx < 3:
            arr = s5.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(cx + card_w + 0.03), Inches(3.22), Inches(0.25), Inches(0.32))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_MUTED
            arr.line.fill.background()

    add_rect(s5, 0.55, 5.75, 12.23, 1.05, fill=C_CARD, border=C_LINE, border_pt=1.0)
    add_textbox(
        s5, 0.75, 5.86, 11.85, 0.85,
        [
            ([r("Why this design matters in practice:", C_INK, True, 13.0)], PP_ALIGN.LEFT, 4),
            ([r("1. Zero test leakage: ", C_A, True, 12.3), r("every parameter (β̂, μ̂ₛ, Σ̃ₛ, B, Aₛ) is learned strictly in .fit(train) and frozen for .transform(test).   ", C_BODY, False, 12.3), r("2. Exact analytical inverse: ", C_BARY, True, 12.3), r("every step is closed-form invertible (.inverse_transform()).", C_BODY, False, 12.3)], PP_ALIGN.LEFT, 0),
        ],
    )

    # =========================================================================
    # SLIDES 6–9: Stages 1–4 Step-by-Step (Core BW-OT)
    # =========================================================================
    # Slide 6: Stage 1
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Stage 1 of 4  •  Biological Residualization", "Set Aside Protected Biology Before Touching Site Distributions", 6, total)
    add_pic_fit(s6, FIG_DIR / "fig04_stage1.png", 0.42, 1.15, 8.35, 4.35)
    add_equation_card(
        s6, 0.55, 5.58, 8.15, 1.28, "Color-Matched Stage 1 Equations",
        [
            [r("Joint fit on train:   ", C_MUTED, False, 12.0), r("X  ≈  ", C_INK, True, 14.0, FONT_MATH), r("γ̂", C_A, True, 14.0, FONT_MATH), sub("A", C_A, True, 14.0), r(" / ", C_MUTED, False, 14.0, FONT_MATH), r("γ̂", C_B, True, 14.0, FONT_MATH), sub("B", C_B, True, 14.0), r(" / ", C_MUTED, False, 14.0, FONT_MATH), r("γ̂", C_C, True, 14.0, FONT_MATH), sub("C", C_C, True, 14.0), r("  +  ", C_INK, False, 14.0, FONT_MATH), r("C·β̂", C_BIO, True, 14.0, FONT_MATH), r("  +  ε", C_MUTED, False, 14.0, FONT_MATH)],
            [r("Residuals for OT:   ", C_MUTED, False, 12.0), r("R", C_SUBJ, True, 14.0, FONT_MATH), r("  =  X  −  ", C_INK, False, 14.0, FONT_MATH), r("C·β̂", C_BIO, True, 14.0, FONT_MATH), r("     →     Z  =  (R − μ", C_INK, False, 13.5, FONT_MATH), sub("R", C_INK, False, 13.5), r(") / σ", C_INK, False, 13.5, FONT_MATH), sub("R", C_INK, False, 13.5)],
        ],
        fill=C_CARD_BIO, border=C_BIO, label_color=C_BIO,
    )
    add_bullet_card(
        s6, 8.92, 1.20, 3.86, 5.66, "How Stage 1 Works",
        [
            [r("Joint regression is critical: ", C_INK, True), r("Fit ", C_BODY), r("site intercepts (γ̂_A, γ̂_B, γ̂_C)", C_B, True), r(" and ", C_BODY), r("biology (C·β̂)", C_BIO, True), r(" jointly (Ridge + optional B-splines for nonlinear Age).", C_BODY)],
            [r("Why jointly? ", C_INK, True), r("If ", C_BODY), r("Site B", C_B, True), r(" recruits older participants, an unadjusted age fit would mistake scanner bias for aging.", C_BODY)],
            [r("Subtract biology ONLY: ", C_INK, True), r("Removing ", C_BODY), r("C·β̂", C_BIO, True), r(" isolates pure site means and covariances in standardized residuals ", C_BODY), r("Z", C_INK, True), r(".", C_BODY)],
            [r("Tracked ★ Subject i*: ", C_SUBJ, True), r("Vertical dotted line in Panel 1a becomes point ", C_BODY), r("z(i*)", C_SUBJ, True), r(" in Panel 1b.", C_BODY)],
        ],
        body_size=12.1,
    )

    # Slide 7: Stage 2
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Stage 2 of 4  •  Small-N Stability", "Double-Shrinkage Covariance Keeps Small Sites Well-Conditioned", 7, total)
    add_pic_fit(s7, FIG_DIR / "fig05_stage2_shrinkage.png", 0.42, 1.15, 8.35, 4.30)
    add_equation_card(
        s7, 0.55, 5.55, 8.15, 1.30, "Color-Matched Double-Shrinkage Formula",
        [
            [r("Σ̃", C_C, True, 15.0, FONT_MATH), sub("C", C_C, True, 15.0), r("  =  α", C_INK, False, 14.5, FONT_MATH), sub("C", C_INK, False, 14.5), r(" · ", C_INK, False, 14.5, FONT_MATH), r("Σ̂", C_C, True, 15.0, FONT_MATH), sub("C", C_C, True, 15.0), sup("LW", C_C, True, 14.0), r("  +  (1 − α", C_INK, False, 14.5, FONT_MATH), sub("C", C_INK, False, 14.5), r(") · ", C_INK, False, 14.5, FONT_MATH), r("Σ̂", C_MUTED, True, 15.0, FONT_MATH), sub("glob", C_MUTED, True, 14.0), sup("LW", C_MUTED, True, 14.0)],
            [r("Adaptive weight:    ", C_MUTED, False, 12.0), r("α", C_INK, True, 13.5, FONT_MATH), sub("s", C_INK, True, 13.5), r("  =  min( 1 ,  n", C_INK, True, 13.5, FONT_MATH), sub("s", C_INK, True, 13.5), r(" / max(2P, 12) )", C_INK, True, 13.5, FONT_MATH)],
        ],
        fill=C_CARD, border=C_C, label_color=C_C,
    )
    add_bullet_card(
        s7, 8.92, 1.20, 3.86, 5.65, "Why Not Use Raw Sample Cov?",
        [
            [r("The small-N trap: ", C_INK, True), r("With P = 100 ROIs and n = 15 scans at ", C_BODY), r("Site C", C_C, True), r(", the empirical covariance is singular — inverting it explodes test noise!", C_BODY)],
            [r("Shrinkage 1 (within-site): ", C_C, True), r("Ledoit-Wolf shrinks noisy eigenvalues analytically with zero hyperparameter tuning.", C_BODY)],
            [r("Shrinkage 2 (toward global): ", C_INK, True), r("Blends site LW with pooled global LW by ", C_BODY), r("αₛ", C_INK, True), r(" (or parent vendor prior in Hierarchical mode).", C_BODY)],
            [r("Result: ", C_INK, True), r("Large hubs (", C_BODY), r("A", C_A, True), r(", ", C_BODY), r("B", C_B, True), r(") use full site covariance; tiny spokes (", C_BODY), r("C", C_C, True), r(") stay rock-solid.", C_BODY)],
        ],
        body_size=12.1,
    )

    # Slide 8: Stage 3
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Stage 3 of 4  •  Multivariate Optimal Transport", "Map Every Site to the Shared Barycenter with Minimal Distortion", 8, total)
    add_pic_fit(s8, FIG_DIR / "fig06_stage3_barycenter.png", 0.42, 1.15, 8.35, 4.30)
    add_equation_card(
        s8, 0.55, 5.53, 8.15, 1.35, "Color-Matched Monge-Brenier Pushforward (Shown for Site B & ★ Subject i*)",
        [
            [r("A", C_B, True, 14.5, FONT_MATH), sub("B", C_B, True, 14.5), r("  =  ", C_INK, False, 14.5, FONT_MATH), r("Σ̃", C_B, True, 14.5, FONT_MATH), sub("B", C_B, True, 14.5), sup("−1/2", C_B, True, 13.5), r(" ( ", C_INK, False, 14.5, FONT_MATH), r("Σ̃", C_B, True, 14.5, FONT_MATH), sub("B", C_B, True, 14.5), sup("1/2", C_B, True, 13.5), r(" · ", C_INK, False, 14.5, FONT_MATH), r("B", C_BARY, True, 15.0, FONT_MATH), r(" · ", C_INK, False, 14.5, FONT_MATH), r("Σ̃", C_B, True, 14.5, FONT_MATH), sub("B", C_B, True, 14.5), sup("1/2", C_B, True, 13.5), r(" )", C_INK, False, 14.5, FONT_MATH), sup("1/2", C_INK, False, 13.5), r(" ", C_INK, False, 14.5, FONT_MATH), r("Σ̃", C_B, True, 14.5, FONT_MATH), sub("B", C_B, True, 14.5), sup("−1/2", C_B, True, 13.5)],
            [r("z", C_SUBJ, True, 14.5, FONT_MATH), sub("harm", C_SUBJ, True, 13.5), r("(i*)", C_SUBJ, True, 14.5, FONT_MATH), r("  =  ", C_INK, False, 14.5, FONT_MATH), r("μ̄", C_BARY, True, 15.0, FONT_MATH), r("  +  ( ", C_INK, False, 14.5, FONT_MATH), r("z(i*)", C_SUBJ, True, 14.5, FONT_MATH), r(" − ", C_INK, False, 14.5, FONT_MATH), r("μ̂", C_B, True, 14.5, FONT_MATH), sub("B", C_B, True, 14.5), r(" ) · ", C_INK, False, 14.5, FONT_MATH), r("A", C_B, True, 14.5, FONT_MATH), sub("B", C_B, True, 14.5), sup("T", C_B, True, 13.5)],
        ],
        fill=C_CARD_WARM, border=C_BARY, label_color=C_BARY,
    )
    add_bullet_card(
        s8, 8.92, 1.20, 3.86, 5.68, "The Geometry of BW-OT",
        [
            [r("1. Shared target (Barycenter): ", C_BARY, True), r("The Bures-Wasserstein barycenter ", C_BODY), r("(μ̄, B)", C_BARY, True), r(" is the unique geometric average of ", C_BODY), r("Σ̃_A", C_A, True), r(", ", C_BODY), r("Σ̃_B", C_B, True), r(", ", C_BODY), r("Σ̃_C", C_C, True), r(" (or pin a canonical reference_site).", C_BODY)],
            [r("2. Why Optimal Transport? ", C_INK, True), r("Infinitely many matrices map ", C_BODY), r("Σ̃_B → B", C_B, True), r(". ", C_BODY), r("A_B", C_B, True), r(" is the unique SPD map minimizing ", C_BODY), r("E‖Z − T(Z)‖²", C_INK, True), r(" — zero arbitrary rotations!", C_BODY)],
            [r("3. Tracked ★ Subject i*: ", C_SUBJ, True), r("Moves along the shortest path from ", C_BODY), r("Site B", C_B, True), r("'s rotated flank onto ", C_BODY), r("B", C_BARY, True), r(".", C_BODY)],
        ],
        body_size=12.0,
    )

    # Slide 9: Stage 4
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Stage 4 of 4  •  Restoration & Final Result", "Restore Protected Biology: Aligned Scanners in Native Feature Units", 9, total)
    add_pic_fit(s9, FIG_DIR / "fig07_before_after.png", 0.45, 1.15, 8.60, 4.30)
    add_equation_card(
        s9, 0.55, 5.58, 8.45, 1.22, "Stage 4 Restoration (Exact Analytical Inverse Exists via Aₛ⁻¹)",
        [[r("X", C_SUBJ, True, 15.0, FONT_MATH), sub("harm", C_SUBJ, True, 13.5), r("(i*)", C_SUBJ, True, 15.0, FONT_MATH), r("  =  ( ", C_INK, False, 14.5, FONT_MATH), r("z", C_SUBJ, True, 15.0, FONT_MATH), sub("harm", C_SUBJ, True, 13.5), r("(i*)", C_SUBJ, True, 15.0, FONT_MATH), r(" · σ", C_INK, False, 14.5, FONT_MATH), sub("R", C_INK, False, 14.5), r(" + μ", C_INK, False, 14.5, FONT_MATH), sub("R", C_INK, False, 14.5), r(" )  +  ", C_INK, False, 14.5, FONT_MATH), r("C(i*)·β̂", C_BIO, True, 15.0, FONT_MATH)]],
        fill=C_CARD_BLUE, border=C_A, label_color=C_A,
    )
    add_bullet_card(
        s9, 9.18, 1.20, 3.60, 5.60, "What Changed?",
        [
            [r("Site ellipses overlap: ", C_INK, True), r("Site A", C_A, True), r(", ", C_BODY), r("Site B", C_B, True), r(", and ", C_BODY), r("Site C", C_C, True), r(" share mean, variance, and cross-ROI correlation.", C_BODY)],
            [r("Biology intact: ", C_BIO, True), r("The purple Age trajectory is preserved in original cm³ and mm units.", C_BODY)],
            [r("★ Subject i* corrected: ", C_SUBJ, True), r("Pulled off Site B's distorted flank back onto the shared biological manifold.", C_BODY)],
            [r("Drop-in table: ", C_INK, True), r("Plug directly into sklearn pipelines, PCA, clustering, or regression.", C_BODY)],
        ],
        body_size=12.1,
    )

    # =========================================================================
    # SLIDE 10: How Standard ComBat Corrects Features (Deep Mechanism)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(
        s10,
        "How Other Methods Work  •  Standard ComBat Mechanism",
        "How ComBat Corrects Features: Feature-by-Feature Empirical-Bayes Scaling",
        10, total,
    )
    add_pic_fit(s10, FIG_DIR / "fig10_combat_mech.png", 0.42, 1.15, 8.65, 4.10)

    add_bullet_card(
        s10, 9.18, 1.18, 3.60, 5.72, "ComBat's 4 Univariate Steps",
        [
            [r("1. Fit biology per ROI: ", C_BIO, True), r("Standard OLS for each feature p independently: ", C_BODY), r("X_p ≈ α_p + C·β̂_p", C_BIO, True), r(".", C_BODY)],
            [r("2. Estimate 1D site params: ", C_B, True), r("Compute each site's mean shift ", C_BODY), r("γ̂_(s,p)", C_B, True), r(" and variance ", C_BODY), r("δ̂²_(s,p)", C_B, True), r(" one feature at a time.", C_BODY)],
            [r("3. EB pool ACROSS features: ", C_INK, True), r("Shrinks ", C_BODY), r("γ̂_(s,p), δ̂²_(s,p)", C_B, True), r(" toward a shared cross-ROI prior (stabilizes small N, assumes ROIs share site behavior).", C_BODY)],
            [r("4. Shift, scale & restore: ", C_INK, True), r("Fixes every 1D histogram, ", C_BODY), r("but acts diagonally — cannot un-rotate cross-ROI covariance!", C_B, True)],
        ],
        body_size=11.6,
    )

    add_equation_card(
        s10, 0.55, 5.38, 8.45, 1.52, "Why ComBat Is Mathematically Diagonal (Cannot Rotate Ellipses)",
        [
            [
                r("x", C_INK, True, 13.8, FONT_MATH), sup("*", C_INK, True, 13.8), sub("i,p", C_INK, False, 13.2),
                r("  =  ( x", C_INK, False, 13.8, FONT_MATH), sub("i,p", C_INK, False, 13.2),
                r(" − ", C_INK, False, 13.8, FONT_MATH), r("c", C_BIO, True, 13.8, FONT_MATH), sub("i", C_BIO, True, 13.2), r("·β̂", C_BIO, True, 13.8, FONT_MATH), sub("p", C_BIO, True, 13.2),
                r(" − ", C_INK, False, 13.8, FONT_MATH), r("γ̂", C_B, True, 13.8, FONT_MATH), sup("*", C_B, True, 13.2), sub("s,p", C_B, True, 13.2),
                r(" ) / ", C_INK, False, 13.8, FONT_MATH), r("δ̂", C_B, True, 13.8, FONT_MATH), sup("*", C_B, True, 13.2), sub("s,p", C_B, True, 13.2),
                r("  +  ", C_INK, False, 13.8, FONT_MATH), r("c", C_BIO, True, 13.8, FONT_MATH), sub("i", C_BIO, True, 13.2), r("·β̂", C_BIO, True, 13.8, FONT_MATH), sub("p", C_BIO, True, 13.2),
            ],
        ],
        notes=[
            [r("▸  In matrix form, ComBat multiplies residuals by ", C_BODY, False, 11.4), r("diag(1/δ̂*_(s,1), …, 1/δ̂*_(s,P))", C_B, True, 11.4, FONT_MATH), r(" — zero off-diagonal terms, so Pearson r(x₁, x₂) inside Site B is strictly unchanged!", C_BODY, False, 11.4)],
        ],
        fill=C_CARD, border=C_B, label_color=C_B,
    )

    # =========================================================================
    # SLIDE 11: Contrast 1 — Raw vs. ComBat vs. toho (BW-OT)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "Contrast 1  •  toho vs. Standard ComBat", "ComBat Aligns 1D Marginals; BW-OT Aligns Full Multivariate Covariance", 11, total)
    add_pic_fit(s11, FIG_DIR / "fig08_vs_combat.png", 0.45, 1.12, 12.43, 3.82)
    add_equation_card(
        s11, 0.55, 5.05, 5.92, 1.85, "Standard ComBat  (Diagonal / Feature-by-Feature)",
        [[r("x", C_INK, True, 13.2, FONT_MATH), sup("*", C_INK, True, 13.2), sub("i,p", C_INK, False, 13.0), r("  =  ( x", C_INK, False, 13.2, FONT_MATH), sub("i,p", C_INK, False, 13.0), r(" − ", C_INK, False, 13.2, FONT_MATH), r("c", C_BIO, True, 13.2, FONT_MATH), sub("i", C_BIO, True, 13.0), r("·β̂", C_BIO, True, 13.2, FONT_MATH), sub("p", C_BIO, True, 13.0), r(" − ", C_INK, False, 13.2, FONT_MATH), r("γ̂", C_B, True, 13.2, FONT_MATH), sub("s,p", C_B, True, 13.0), r(" ) / ", C_INK, False, 13.2, FONT_MATH), r("δ̂", C_B, True, 13.2, FONT_MATH), sub("s,p", C_B, True, 13.0), r("  +  ", C_INK, False, 13.2, FONT_MATH), r("c", C_BIO, True, 13.2, FONT_MATH), sub("i", C_BIO, True, 13.0), r("·β̂", C_BIO, True, 13.2, FONT_MATH), sub("p", C_BIO, True, 13.0)]],
        notes=[
            [r("▸  Scales each feature independently (diagonal) — ", C_BODY, False, 11.4), r("cannot fix rotated correlations", C_B, True, 11.4), r(" (Site B stays r = −0.49 vs. +0.81!).", C_BODY, False, 11.4)],
            [r("▸  Multivariate ML (RF / SVM / PCA) can still decode scanner from correlation fingerprints.", C_MUTED, False, 11.1)],
        ],
        fill=C_CARD, border=C_B, label_color=C_B,
    )
    add_equation_card(
        s11, 6.85, 5.05, 5.93, 1.85, "toho BW-OT  (Full P×P Optimal Transport)",
        [[r("z", C_INK, True, 13.2, FONT_MATH), sub("harm", C_INK, True, 12.5), r("(i)  =  ", C_INK, False, 13.2, FONT_MATH), r("μ̄", C_BARY, True, 13.5, FONT_MATH), r("  +  ( z(i) − ", C_INK, False, 13.2, FONT_MATH), r("μ̂", C_B, True, 13.2, FONT_MATH), sub("s", C_B, True, 13.0), r(" ) · ", C_INK, False, 13.2, FONT_MATH), r("A", C_B, True, 13.5, FONT_MATH), sub("s", C_B, True, 13.0), sup("T", C_B, True, 13.0), r("    (full SPD P×P)", C_MUTED, False, 11.5)]],
        notes=[
            [r("▸  Aligns means, variances, ", C_BODY, False, 11.4), r("AND cross-feature correlations jointly", C_BARY, True, 11.4), r(" with minimal Euclidean movement.", C_BODY, False, 11.4)],
            [r("▸  Collapses multivariate site-classifier AUC while preserving biological geometry.", C_MUTED, False, 11.1)],
        ],
        fill=C_CARD_WARM, border=C_BARY, label_color=C_BARY,
    )

    # =========================================================================
    # SLIDE 12: How PCNtoolkit (Bayesian HBR) Corrects Features + Contrast 2
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "How Other Methods Work  •  PCNtoolkit (Bayesian HBR) vs. toho", "How PCNtoolkit Corrects Features: Per-ROI Bayesian Normative Z-Scores", 12, total)
    add_pic_fit(s12, FIG_DIR / "fig09_vs_pcn.png", 0.55, 1.10, 12.23, 3.72)

    add_equation_card(
        s12, 0.55, 4.92, 5.92, 2.02, "PCNtoolkit / HBR  (Hierarchical Bayesian Normative Modeling)",
        [[r("y", C_INK, False, 12.6, FONT_MATH), sub("i,p", C_INK, False, 12.2), r(" ~ SHASH/N( f", C_INK, False, 12.6, FONT_MATH), sub("p", C_INK, False, 12.2), r("(", C_INK, False, 12.6, FONT_MATH), r("age", C_BIO, True, 12.6, FONT_MATH), sub("i", C_BIO, True, 12.2), r(") + ", C_INK, False, 12.6, FONT_MATH), r("u", C_B, True, 12.6, FONT_MATH), sub("s,p", C_B, True, 12.2), r(", σ", C_INK, False, 12.6, FONT_MATH), sup("2", C_INK, False, 12.2), sub("p", C_INK, False, 12.2), r("(", C_INK, False, 12.6, FONT_MATH), r("age", C_BIO, True, 12.6, FONT_MATH), sub("i", C_BIO, True, 12.2), r(", ", C_INK, False, 12.6, FONT_MATH), r("s", C_B, True, 12.6, FONT_MATH), r(") ) → ", C_INK, False, 12.6, FONT_MATH), r("z", C_SUBJ, True, 12.8, FONT_MATH), sub("p", C_SUBJ, True, 12.2), r("(i*)", C_SUBJ, True, 12.8, FONT_MATH)]],
        notes=[
            [r("▸  Mechanism: ", C_INK, True, 11.1), r("Runs MCMC/VI per ROI to learn posterior lifespan curves + random site intercepts/slopes, then maps each scan to a site-adjusted ", C_BODY, False, 11.1), r("normative z-score", C_SUBJ, True, 11.1), r(".", C_BODY, False, 11.1)],
            [r("▸  New sites (Mode B): ", C_INK, True, 11.1), r("Adapts site posteriors from local calibration scans (~15–25+) using pre-trained lifespan priors (minutes–hours; univariate per ROI).", C_MUTED, False, 11.0)],
        ],
        fill=C_CARD, border=C_INK, label_color=C_INK,
    )
    add_equation_card(
        s12, 6.85, 4.92, 5.93, 2.02, "toho BW-OT  (Fast Multivariate Feature-Space Operator)",
        [[r("X", C_SUBJ, True, 13.0, FONT_MATH), sub("harm", C_SUBJ, True, 12.2), r("(i*)", C_SUBJ, True, 13.0, FONT_MATH), r("  =  ", C_INK, False, 13.0, FONT_MATH), r("T", C_B, True, 13.0, FONT_MATH), sub("s", C_B, True, 12.5), r("(X(i*) − ", C_INK, False, 13.0, FONT_MATH), r("C·β̂", C_BIO, True, 13.0, FONT_MATH), r(") + ", C_INK, False, 13.0, FONT_MATH), r("C·β̂", C_BIO, True, 13.0, FONT_MATH), r("   (native units)", C_MUTED, False, 11.3)]],
        notes=[
            [r("▸  Mechanism: ", C_INK, True, 11.1), r("Closed-form multivariate SPD transport maps the ", C_BODY, False, 11.1), r("entire P-dimensional vector jointly", C_BARY, True, 11.1), r(" back into original units in ~0.1 seconds.", C_BODY, False, 11.1)],
            [r("▸  Complementary: ", C_INK, True, 11.1), r("Use PCNtoolkit when per-ROI normative centiles & Bayesian uncertainty are the goal; use toho when you need harmonized multivariate tables.", C_MUTED, False, 11.0)],
        ],
        fill=C_CARD_WARM, border=C_BARY, label_color=C_BARY,
    )

    # =========================================================================
    # SLIDE 13: Comparison Matrix
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    add_header(s13, "Synthesis  •  Choosing the Right Tool", "ComBat vs. PCNtoolkit (HBR) vs. toho (BW-OT) at a Glance", 13, total, show_legend=False)
    headers13 = ["Dimension", "Standard ComBat", "PCNtoolkit (Bayesian HBR)", "toho (BW-OT)"]
    rows13 = [
        ["Output Space", "Harmonized features\n(native units)", "Per-ROI normative z-scores\n& centile curves", "Harmonized features\n(native units, exact inverse)"],
        ["Multivariate\nCovariance Alignment", "No — diagonal (1D scale\nper feature independently)", "No — univariate per ROI\n(ignores cross-ROI covariance)", "Yes — full P×P SPD\nMonge-Brenier optimal transport"],
        ["Pre-Trained Weights\nNeeded?", "No — fits directly on\nyour multi-site table", "Often uses pre-trained 50k+\nLifespan Brain Charts", "No — fits on your table in ms\n(or save/adapt .toho weights)"],
        ["Small-N & Unseen\nSite Handling", "EB across features;\nno unseen-site mode", "Hierarchical priors; Mode B\nBayesian calibration (~15–25+)", "Double LW shrinkage; ms\nadapt_unseen_site (n_cal ≥ 3–5)"],
        ["Typical Runtime\n(N ≈ 1,000, P ≈ 100)", "~0.1 – 0.3 seconds", "Minutes to hours\n(MCMC / VI per feature)", "~0.1 – 0.2 seconds\n(pure NumPy / SciPy)"],
        ["Best-Fit Use Case", "Quick univariate ROI mean/\nscale harmonization", "Clinical per-ROI deviation\nmaps & posterior uncertainty", "Multivariate ML, connectomics,\nIDPs/IQMs & general tabular data"],
    ]
    tbl13 = s13.shapes.add_table(len(rows13) + 1, 4, Inches(0.55), Inches(1.20), Inches(12.23), Inches(5.70)).table
    for j, w in enumerate([2.25, 3.15, 3.25, 3.58]):
        tbl13.columns[j].width = Inches(w)
    for j, (ht, hf) in enumerate(zip(headers13, [C_INK, C_MUTED, C_BIO, C_A], strict=True)):
        style_cell(tbl13.cell(0, j), [r(ht, C_WHITE, True, 12.8)], fill=hf, align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)
    for i, rvals in enumerate(rows13, start=1):
        row_bg = C_WHITE if i % 2 == 1 else C_CARD
        for j, val in enumerate(rvals):
            bg = (C_CARD_BLUE if i % 2 == 1 else RGBColor(0xE0, 0xF2, 0xFE)) if j == 3 else row_bg
            style_cell(tbl13.cell(i, j), [r(val, C_INK if j in (0, 3) else C_BODY, j in (0, 3), 11.4)], fill=bg, margin_lr=0.10, margin_tb=0.06)

    # =========================================================================
    # SLIDE 14: Extensions Deep-Dive 1 — Shrink-Quantile & BW-OT-LS
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    add_header(s14, "Extensions Deep-Dive (1 of 3)  •  Non-Gaussian Tails & Biological Variance", "Handling Skewed Distributions (Shrink-Quantile) & Heteroscedasticity (BW-OT-LS)", 14, total)
    add_pic_fit(s14, FIG_DIR / "fig14_ext_quantile_ls.png", 0.55, 1.12, 12.23, 3.92)

    add_equation_card(
        s14, 0.55, 5.14, 5.92, 1.76, "Extension 1: Shrink-Quantile + BW-OT  (quantile_pre='auto')",
        [[r("q̃", C_B, True, 13.0, FONT_MATH), sub("s,p", C_B, True, 12.2), r(" = w", C_INK, False, 13.0, FONT_MATH), sub("s", C_INK, False, 12.2), r("·q", C_B, True, 13.0, FONT_MATH), sub("s,p", C_B, True, 12.2), r(" + (1−w", C_INK, False, 13.0, FONT_MATH), sub("s", C_INK, False, 12.2), r(")·q̄", C_BARY, True, 13.0, FONT_MATH), sub("p", C_BARY, True, 12.2), r("   where  w", C_MUTED, False, 11.5, FONT_MATH), sub("s", C_MUTED, False, 11.2), r(" = n", C_MUTED, False, 11.5, FONT_MATH), sub("s", C_MUTED, False, 11.2), r("/(n", C_MUTED, False, 11.5, FONT_MATH), sub("s", C_MUTED, False, 11.2), r("+25)", C_MUTED, False, 11.5, FONT_MATH)]],
        notes=[
            [r("▸  Monotone 1D Wasserstein-1 warp aligns skewed/heavy-tailed marginals ", C_BODY, False, 11.1), r("before BW-OT", C_BARY, True, 11.1), r(", with per-site n ≥ 25 gating so tiny sites never overfit.", C_BODY, False, 11.1)],
        ],
        fill=C_CARD_WARM, border=C_BARY, label_color=C_BARY,
    )
    add_equation_card(
        s14, 6.85, 5.14, 5.93, 1.76, "Extension 2: Heteroscedastic BW-OT-LS  (heteroscedastic=True)",
        [[r("r̃", C_INK, True, 13.0, FONT_MATH), sub("i,p", C_INK, False, 12.2), r(" = r", C_INK, False, 13.0, FONT_MATH), sub("i,p", C_INK, False, 12.2), r(" / ", C_INK, False, 13.0, FONT_MATH), r("σ̂", C_BIO, True, 13.0, FONT_MATH), sub("p", C_BIO, True, 12.2), r("(c", C_BIO, True, 13.0, FONT_MATH), sub("i", C_BIO, True, 12.2), r(")  →  OT  →  ", C_INK, False, 12.5, FONT_MATH), r("σ̂", C_BIO, True, 13.0, FONT_MATH), sub("p", C_BIO, True, 12.2), r("(c", C_BIO, True, 13.0, FONT_MATH), sub("i", C_BIO, True, 12.2), r(")·r̃", C_INK, False, 13.0, FONT_MATH), sup("harm", C_INK, False, 11.5)]],
        notes=[
            [r("▸  Regularized Ridge B-spline log-scale model preserves age/sex-dependent biological variance (ComBatLS-style) in closed form (~50× faster than GAMLSS).", C_BODY, False, 11.1)],
        ],
        fill=C_CARD_BIO, border=C_BIO, label_color=C_BIO,
    )

    # =========================================================================
    # SLIDE 15: Extensions Deep-Dive 2 — Longitudinal LME & Continuous IQMs
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    add_header(s15, "Extensions Deep-Dive (2 of 3)  •  Repeated Measures & Acquisition Drift", "Longitudinal Trajectories (LME + REML) & Continuous Scanner IQM Removal", 15, total)
    add_pic_fit(s15, FIG_DIR / "fig15_ext_long_iqm.png", 0.55, 1.12, 12.23, 3.92)

    add_equation_card(
        s15, 0.55, 5.14, 5.92, 1.76, "Extension 3: Longitudinal BW-OT  (subject_col, lme_solver='reml')",
        [[r("R", C_INK, True, 13.0, FONT_MATH), sub("i,t", C_INK, False, 12.2), r(" = Z", C_INK, False, 13.0, FONT_MATH), sub("i,t", C_INK, False, 12.2), r(" − ", C_INK, False, 13.0, FONT_MATH), r("C·β̂", C_BIO, True, 13.0, FONT_MATH), r(" − (", C_INK, False, 13.0, FONT_MATH), r("û", C_SUBJ, True, 13.0, FONT_MATH), sub("0,i", C_SUBJ, True, 12.2), r(" + ", C_SUBJ, True, 13.0, FONT_MATH), r("û", C_SUBJ, True, 13.0, FONT_MATH), sub("1,i", C_SUBJ, True, 12.2), r("·t", C_SUBJ, True, 13.0, FONT_MATH), r(")", C_INK, False, 13.0, FONT_MATH)]],
        notes=[
            [r("▸  Separates individual baselines & slopes (exact Profile REML or ridge-BLUP) to erase mid-study scanner upgrades; for a new subject, ", C_BODY, False, 11.1), r("û", C_SUBJ, True, 11.1), r(" is predicted from its own rows.", C_BODY, False, 11.1)],
        ],
        fill=C_CARD_PINK, border=C_SUBJ, label_color=C_SUBJ,
    )
    add_equation_card(
        s15, 6.85, 5.14, 5.93, 1.76, "Extension 4: Continuous IQMs  (nuisance_cols, nuisance_cv_groups)",
        [[r("R", C_INK, True, 13.0, FONT_MATH), sub("clean", C_C, True, 12.0), r(" = R − w", C_INK, False, 13.0, FONT_MATH), sub("OOD", C_B, True, 12.0), r(" · (", C_INK, False, 13.0, FONT_MATH), r("M", C_B, True, 13.0, FONT_MATH), sub("⊥bio", C_BIO, True, 12.0), r(" · θ̂", C_B, True, 13.0, FONT_MATH), sub("LOSO", C_C, True, 12.0), r(")", C_INK, False, 13.0, FONT_MATH)]],
        notes=[
            [r("▸  FWL orthogonalization guarantees zero attenuation of protected biology; downdated LOSO-CV + Mahalanobis OOD damping protect unseen scanners (site-free or hybrid).", C_BODY, False, 11.1)],
        ],
        fill=C_CARD_TEAL, border=C_C, label_color=C_C,
    )

    # =========================================================================
    # SLIDE 16: Extensions Deep-Dive 3 — Unseen Adaptation, Domains, Multi-Batch, Federated
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    add_header(s16, "Extensions Deep-Dive (3 of 3)  •  Real-World Deployment & Consortia", "Unseen-Site Onboarding, Physical Domains, Multi-Batch & Federated BW-OT", 16, total)
    add_pic_fit(s16, FIG_DIR / "fig16_ext_multibatch_adapt.png", 0.55, 1.12, 12.23, 3.80)

    ext3_cards = [
        (
            "Unseen-Site Onboarding", C_C, C_CARD_TEAL,
            [
                [r("adapt_unseen_site(cal_df)", C_C, True, 10.8, FONT_CODE), r(" computes a new hospital's map Aₛ* in milliseconds from ", C_BODY, False, 11.0), r("5–20 local scans", C_INK, True, 11.0), r(" — zero training data needed.", C_BODY, False, 11.0)],
            ],
        ),
        (
            "Physical Domain Links", C_A, C_CARD_BLUE,
            [
                [r("domain_mode='auto'", C_A, True, 10.8, FONT_CODE), r(" wraps BW-OT in bijective ", C_BODY, False, 11.0), r("softplus / log / logit", C_A, True, 11.0), r(" warps: strictly zero negative volumes or out-of-(0,1) FA values.", C_BODY, False, 11.0)],
            ],
        ),
        (
            "Multi-Batch Topology", C_BARY, C_CARD_WARM,
            [
                [r("site_col=['vendor','site']", C_BARY, True, 9.6, FONT_CODE), r(" auto-detects nested (Hierarchical EB ladder + vendor mean BLUP) vs. crossed (Joint-Mean + Wishart gating).", C_BODY, False, 10.9)],
            ],
        ),
        (
            "2-Round Federated BW-OT", C_BIO, C_CARD_BIO,
            [
                [r("fit_federated()", C_BIO, True, 10.4, FONT_CODE), r(" (experimental) sends per-site statistics, with limits on small groups — ", C_BODY, False, 10.9), r("equal", C_BIO, True, 10.9), r(" to a non-robust pooled fit.", C_BODY, False, 10.9)],
            ],
        ),
    ]
    cw4, gap4 = 2.89, 0.22
    for idx, (hd, col, bg, blts) in enumerate(ext3_cards):
        add_bullet_card(s16, 0.55 + idx * (cw4 + gap4), 5.04, cw4, 1.92, hd, blts, fill=bg, border=col, heading_color=col, body_size=10.9)

    # =========================================================================
    # SLIDE 17: Pre-Trained Models vs. Fit-From-Scratch (Deployment Workflows)
    # =========================================================================
    s17 = prs.slides.add_slide(blank)
    add_header(
        s17,
        "Practical Deployment  •  Pre-Trained Weights vs. Fit-From-Scratch",
        "Are Pre-Trained Models Needed? No — Fit Directly, Save & Reuse When Helpful",
        17, total, show_legend=False,
    )

    # Big clear answer banner at top
    add_rect(s17, 0.55, 1.18, 12.23, 0.92, fill=C_CARD_BLUE, border=C_A, border_pt=1.5)
    add_textbox(
        s17, 0.75, 1.24, 11.83, 0.80,
        [
            ([r("Short Answer: ", C_A, True, 14.5), r("toho does NOT require pre-trained weights (and ships no fixed brain-atlas charts).", C_INK, True, 14.5)], PP_ALIGN.LEFT, 3),
            ([r("Unlike PCNtoolkit's 50k-subject Lifespan Brain Charts (which lock you into specific FreeSurfer/FSL pipelines), toho fits directly on ANY merged multi-site DataFrame in ~0.1 seconds — and lets you save/reuse lightweight .toho models whenever you need frozen references.", C_BODY, False, 11.8)], PP_ALIGN.LEFT, 0),
        ],
        valign=MSO_ANCHOR.MIDDLE, margin_in=0.0,
    )

    workflows = [
        (
            "WORKFLOW A  (MOST COMMON)", "Direct Multi-Site Table Correction", C_A, C_CARD_BLUE,
            [
                [r("When to use: ", C_INK, True), r("You already have a merged multi-site DataFrame (2+ sites) for analysis or CV.", C_BODY)],
                [r("How it works: ", C_INK, True), r("Instantiate ", C_BODY), r("TohoHarmonizer", C_A, True, 10.5, FONT_CODE), r(" and call ", C_BODY), r("harm.fit_transform(df)", C_A, True, 10.5, FONT_CODE), r(" directly — zero external weights needed.", C_BODY)],
                [r("Cross-validation: ", C_INK, True), r("Drop inside an sklearn ", C_BODY), r("Pipeline", C_A, True, 10.8, FONT_CODE), r(" so every fold fits strictly on train.", C_BODY)],
            ],
        ),
        (
            "WORKFLOW B  (REUSABLE .toho FILE)", "Train Once, Freeze & Onboard New Sites", C_C, C_CARD_TEAL,
            [
                [r("When to use: ", C_INK, True), r("You want a frozen reference space for future test cohorts or brand-new hospitals.", C_BODY)],
                [r("How it works: ", C_INK, True), r("Fit on your consortium → ", C_BODY), r("harm.save('ref.toho')", C_C, True, 10.6, FONT_CODE), r(" (pickle-free JSON+NPZ, KB–MB).", C_BODY)],
                [r("New scanner onboarding: ", C_INK, True), r("Call ", C_BODY), r("adapt_unseen_site(cal_df)", C_C, True, 10.6, FONT_CODE), r(" on 5–20 local scans (no training data needed!).", C_BODY)],
            ],
        ),
        (
            "WORKFLOW C  (MULTI-HOSPITAL, EXPERIMENTAL)", "2-Round Federated Harmonization", C_BIO, C_CARD_BIO,
            [
                [r("When to use: ", C_INK, True), r("Hospitals cannot merge raw subject rows into a central DataFrame.", C_BODY)],
                [r("How it works: ", C_INK, True), r("Each site sends summary statistics (n ≥ min_site_n) via ", C_BODY), r("fit_federated()", C_BIO, True, 10.6, FONT_CODE), r(".", C_BODY)],
                [r("Result: ", C_INK, True), r("With equal spline bounds and quantiles, the ", C_BODY), r("same Barycenter & maps", C_BIO, True), r(" (max diff < 1e-6) as a pooled fit with robust=False.", C_BODY)],
            ],
        ),
    ]
    ww, wgap = 3.88, 0.29
    for idx, (tag, wtitle, col, bg, blts) in enumerate(workflows):
        wx = 0.55 + idx * (ww + wgap)
        add_rect(s17, wx, 2.30, ww, 4.55, fill=bg, border=col, border_pt=1.5)
        add_rect(s17, wx, 2.30, ww, 0.36, fill=col, border=None, rounded=False)
        add_textbox(s17, wx + 0.10, 2.33, ww - 0.20, 0.30, [([r(tag, C_WHITE, True, 10.0)], PP_ALIGN.CENTER, 0)], margin_in=0.0)
        add_textbox(s17, wx + 0.14, 2.75, ww - 0.28, 0.55, [([r(wtitle, C_INK, True, 14.0)], PP_ALIGN.LEFT, 0)], margin_in=0.0)
        paras: list[tuple[list[RunSpec], Any, float]] = []
        for b_runs in blts:
            pref: list[RunSpec] = [r("▸  ", col, True, 11.8)] + [(t, c, b, s if s is not None else 11.8, f, bl) for (t, c, b, s, f, bl) in b_runs]
            paras.append((pref, PP_ALIGN.LEFT, 8))
        add_textbox(s17, wx + 0.14, 3.38, ww - 0.28, 3.35, paras)

    # =========================================================================
    # SLIDE 18: How Much & What Kind of Data Is Needed? (Concrete Sample-Size Guide)
    # =========================================================================
    s18 = prs.slides.add_slide(blank)
    add_header(
        s18,
        "Practical Deployment  •  Data & Sample-Size Requirements",
        "How Much Data Is Needed to Train From Scratch vs. Adapt a New Site?",
        18, total, show_legend=False,
    )

    # Left: Concrete sample-size regime table (native PPTX)
    ss_headers = ["Regime / Sample Size", "What toho Does Automatically", "Reliability & Guidance"]
    ss_rows = [
        ("New site: n_cal = 0\n(true zero-shot)", "Applies continuous IQM model (nuisance_cols) and/or EB-shrunk parent vendor map", "Requires IQMs or known vendor with ≥2 training scanners; moderate shift removal"),
        ("Ultra-small site\n(n_site = 1 – 4)", "Aligns site mean; covariance falls back safely to global LW (or vendor) prior (α = 0)", "Safe mean correction; never singular; full covariance alignment needs n ≥ 5"),
        ("Small-N site / adapt\n(n_site or n_cal = 5 – 24)", "Double-shrinkage BW-OT (α = n / max(2P, 12)); quantile pre-alignment auto-skipped", "Sweet spot for onboarding a new hospital (n_cal = 5–20) or small spoke sites"),
        ("Medium / Large site\n(n_site ≥ 25)", "Full BW-OT + auto-gated Shrink-Quantile (if excess skew ≥ 0.35); α → 1 once n ≥ 2P", "Strongest nonlinear + full multivariate covariance alignment"),
        ("Training from scratch\n(whole merged table)", "Fits biology β̂, global prior Σ̂_glob, Barycenter B, and all per-site maps Aₛ", "Recommended: ≥2 sites, N_total ≥ max(50, 2P), ≥15–25 scans/major site + overlapping covariates"),
    ]
    tbl18 = s18.shapes.add_table(len(ss_rows) + 1, 3, Inches(0.55), Inches(1.18), Inches(8.25), Inches(4.28)).table
    for j, w in enumerate([2.10, 3.25, 2.90]):
        tbl18.columns[j].width = Inches(w)
    for j, ht in enumerate(ss_headers):
        style_cell(tbl18.cell(0, j), [r(ht, C_WHITE, True, 11.2)], fill=C_INK)
    accents18 = [C_MUTED, C_B, C_C, C_A, C_BARY]
    bgs18 = [C_CARD, C_WHITE, C_CARD_TEAL, C_CARD_BLUE, C_CARD_WARM]
    for i, (reg, does, guid) in enumerate(ss_rows, start=1):
        style_cell(tbl18.cell(i, 0), [r(reg, accents18[i - 1], True, 10.4)], fill=bgs18[i - 1])
        style_cell(tbl18.cell(i, 1), [r(does, C_INK, False, 10.3)], fill=C_WHITE if i % 2 == 1 else C_CARD)
        style_cell(tbl18.cell(i, 2), [r(guid, C_BODY, False, 10.2)], fill=C_WHITE if i % 2 == 1 else C_CARD)

    # Right: Data quality checklist card
    add_bullet_card(
        s18, 8.98, 1.18, 3.80, 4.28, "What Kind of Data Works Best?",
        [
            [r("Finite numeric features: ", C_INK, True), r("Impute/drop NaNs first; arbitrary units & scales (10⁶ span) are auto-standardized.", C_BODY)],
            [r("Covariate overlap: ", C_BIO, True), r("Sites should overlap in Age/Sex so shared biology β̂ isn't confounded with site ID (or include traveling subjects).", C_BODY)],
            [r("High-P (P > N_site): ", C_C, True), r("Supported natively via double shrinkage (e.g., ABIDE P=254 with max n_site=140 works cleanly).", C_BODY)],
            [r("Built-in QA audit: ", C_A, True), r("Run ", C_BODY), r("audit_harmonization()", C_A, True, 10.5, FONT_CODE), r(" to verify Site η², OOS RF AUC, and small-N warnings.", C_BODY)],
        ],
        fill=C_CARD, border=C_LINE, heading_color=C_INK, body_size=11.1,
    )

    # Bottom minimal Python quickstart + audit bar
    add_rect(s18, 0.55, 5.62, 12.23, 1.32, fill=C_INK, border=None)
    add_textbox(
        s18, 0.75, 5.69, 11.85, 1.18,
        [
            ([r("Quickstart — Direct Fit, Audit, Save, & Onboard an Unseen Hospital:", RGBColor(0x94, 0xA3, 0xB8), True, 10.2)], PP_ALIGN.LEFT, 3),
            (
                [
                    r("from toho import TohoHarmonizer, audit_harmonization\n", RGBColor(0x93, 0xC5, 0xFD), True, 11.0, FONT_CODE),
                    r("harm = TohoHarmonizer(feature_cols=rois, site_col='site_id', covar_cols=['age','sex'], spline_cols=['age']).fit(train_df)\n", C_WHITE, False, 11.0, FONT_CODE),
                    r("test_h = harm.transform(test_df);  harm.save('consortium.toho')         # freeze & reuse anywhere\n", RGBColor(0x86, 0xEF, 0xAC), False, 11.0, FONT_CODE),
                    r("adapted = harm.adapt_unseen_site(new_hospital_cal_df, inplace=False)    # 5-20 scans -> instant map", RGBColor(0xFD, 0xE6, 0x8A), False, 11.0, FONT_CODE),
                ],
                PP_ALIGN.LEFT, 0,
            ),
        ],
        margin_in=0.02,
    )

    # =========================================================================
    # Attach Presenter-Ready Speaker Notes to All 18 Slides
    # =========================================================================
    speaker_notes: list[str] = [
        # Slide 1
        (
            "TITLE SLIDE — Opening & Color Map (~30 sec)\n"
            "• Goal of this talk: give an intuitive, geometric picture of how toho (Transport-Optimal Harmonization Operator) works, "
            "starting from a plain merged multi-site DataFrame, and clearly contrast it against standard ComBat and PCNtoolkit's Bayesian HBR.\n"
            "• Point out the color legend in the bottom-left box: throughout EVERY slide, Site A is blue, Site B is orange, Site C is teal (a small-N site), "
            "protected biological covariates like Age are purple, the shared Barycenter target is gold, and one concrete participant — Subject i* — is tracked as a magenta star.\n"
            "• Transition: Let's start with what the raw input actually looks like."
        ),
        # Slide 2
        (
            "WORKED WALKTHROUGH 1 — Starting From a Merged Multi-Site DataFrame (~45 sec)\n"
            "• A very common question right away is: 'Do I need pre-trained weights, or can I just harmonize my own multi-site table?' "
            "You do NOT need pre-trained weights. You start with a standard merged DataFrame containing your sites, optional biological covariates (Age, Sex), "
            "optional metadata like vendor/subject/IQMs, and your numeric features.\n"
            "• Highlight the real-world messiness visible right in this table: Subject i* (magenta row) is a 46-year-old at Site B; "
            "row sub_84 has a 19.4 cm³ segmentation spike in hippocampal volume; Site C only has 15 scans; and wm_lesion has exact zeros.\n"
            "• Transition: When you call .fit() on this DataFrame, toho diagnoses these properties and routes them to the right transformations."
        ),
        # Slide 3
        (
            "WORKED WALKTHROUGH 2 — Data Characteristics -> Transformations (~60 sec)\n"
            "• Walk down the table separating what is 'Always On', 'Auto-gated', and 'Opt-in' (one flag on TohoHarmonizer).\n"
            "• Always on: Core 4-stage BW-OT handles shifted means AND rotated cross-ROI correlations.\n"
            "• Automatic guardrails: Small-N sites (like Site C, n=15) automatically get double covariance shrinkage and skip risky quantile warping; "
            "gross QC spikes (>10 MAD or ≥0.2% outliers) automatically trigger Huber robust Stage 1/3; skewed large sites (n ≥ 25) automatically activate Shrink-Quantile.\n"
            "• Opt-in extensions: One keyword turns on heteroscedastic variance preservation (BW-OT-LS), longitudinal random effects, continuous IQM removal, "
            "hierarchical multi-batch priors, or physical domain links (strictly positive/bounded outputs).\n"
            "• Transition: To make the geometry concrete, let's zoom into just two features from this table — Hippocampal Volume and Entorhinal Thickness — and walk through base BW-OT."
        ),
        # Slide 4
        (
            "WORKED WALKTHROUGH 3 — Our 2D Running Example (~45 sec)\n"
            "• Here are those two correlated features across our 3 sites. Look at the 1D histograms along the top and right edges: "
            "you can see mean and variance shifts between Site A (blue), Site B (orange), and Site C (teal).\n"
            "• Now look at the 2D scatter: Site B's orange ellipse isn't just shifted right — it is ROTATED relative to Sites A and C, "
            "distorting the cross-ROI correlation between hippocampus and entorhinal cortex.\n"
            "• Meanwhile, the purple arrow shows the true biological Age decline that we MUST preserve.\n"
            "• Keep your eye on the magenta star (Subject i*, age 46, Site B) pushed out onto Site B's distorted flank — we'll follow this exact point through every stage."
        ),
        # Slide 5
        (
            "CORE BW-OT PIPELINE AT A GLANCE (~45 sec)\n"
            "• Base BW-OT has four clean, deterministic stages, all learned strictly on training data:\n"
            "  Stage 1 (purple): Fit and subtract protected biology C·β̂ to isolate site residuals.\n"
            "  Stage 2 (teal): Estimate double-shrunk site covariances so small sites stay stable.\n"
            "  Stage 3 (gold): Find the shared Bures-Wasserstein Barycenter B and push each site onto it via its unique minimal-distortion SPD map A_s.\n"
            "  Stage 4 (blue): Unscale residuals and add protected biology C·β̂ back in original units.\n"
            "• Emphasize the bottom strip: zero test leakage (native sklearn fit/transform) and exact analytical invertibility (.inverse_transform())."
        ),
        # Slide 6
        (
            "STAGE 1 — Biological Residualization (~45 sec)\n"
            "• Panel 1a plots Hippocampal Volume vs. Age. Notice we fit the site intercepts (dashed blue/orange/teal curves) JOINTLY with the shared purple biological curve C·β̂.\n"
            "• Why jointly? Because in real multi-site cohorts, sites rarely have identical age distributions. If Site B happens to be older, "
            "fitting Age without site indicators would absorb scanner bias into the Age slope.\n"
            "• Once we subtract ONLY C·β̂ (not the site intercepts!), we get the residual space Z in Panel 1b. "
            "Notice how the magenta vertical gap for Subject i* in Panel 1a becomes the exact magenta star z(i*) in Panel 1b — biology is safely set aside."
        ),
        # Slide 7
        (
            "STAGE 2 — Double-Shrinkage Site Covariance (~45 sec)\n"
            "• In 2D, sample covariance is easy, but in neuroimaging you often have P = 100 ROIs and a spoke site like Site C with only n = 15 scans. "
            "A raw empirical covariance matrix is rank-deficient (singular) — inverting it blows up out-of-sample noise.\n"
            "• Panel 1 shows Site C (teal): the dashed skinny ellipse is the noisy raw sample covariance; the dotted gray ellipse is the pooled global Ledoit-Wolf prior; "
            "the solid teal ellipse is the double-shrunk Σ̃_C.\n"
            "• Panel 2 shows the closed-form blend weight α_s = min(1, n_s / max(2P, 12)): large hubs (Sites A and B) trust their own covariance fully, "
            "while small sites borrow multivariate stability smoothly from the global prior (or their parent vendor in Hierarchical mode)."
        ),
        # Slide 8
        (
            "STAGE 3 — Bures-Wasserstein Barycenter & Monge-Brenier Transport (~60 sec)\n"
            "• This is the geometric heart of toho. Given the stabilized site covariances Σ̃_A, Σ̃_B, Σ̃_C, we compute their unique Bures-Wasserstein Fréchet Barycenter (μ̄, B) — the gold ellipse in Panel 3a — "
            "using 12 fast fixed-point iterations (or you can pin B to a canonical reference_site).\n"
            "• Why Optimal Transport instead of arbitrary covariance whitening? Infinitely many matrices map Σ̃_B to B (any orthogonal rotation still matches the covariance, "
            "which could flip or scramble features!). The symmetric positive-definite Monge-Brenier map A_B is the UNIQUE linear map that moves points the shortest Euclidean distance on average (minimizing E‖Z − T(Z)‖²).\n"
            "• Panel 3b visualizes A_B's minimal-distortion vector field turning Site B's orange ellipse smoothly onto gold B, and Panel 3a shows our magenta star moving directly from z(i*) to z_harm(i*)."
        ),
        # Slide 9
        (
            "STAGE 4 — Restoration & Final Result (~35 sec)\n"
            "• Finally, we undo residual standardization and add the frozen biological term C(i*)·β̂ back.\n"
            "• Compare Left (Raw) vs. Right (After toho BW-OT) on identical axes: all three colored ellipses now overlap cleanly in location, spread, AND orientation; "
            "the purple Age trajectory is preserved in original cm³ and mm units; and Subject i* (magenta star) has moved cleanly off Site B's distorted flank back onto the shared manifold.\n"
            "• Because every matrix A_s is strictly SPD, the entire pipeline has an exact analytical inverse."
        ),
        # Slide 10
        (
            "HOW STANDARD COMBAT CORRECTS FEATURES (~50 sec)\n"
            "• Now let's look mechanically at how standard ComBat transforms observations so the contrast is crystal clear.\n"
            "• ComBat fits a separate univariate OLS regression for each feature p, estimates per-site mean γ_(s,p) and variance δ²_(s,p), "
            "uses Empirical Bayes to pool those parameters ACROSS features (stabilizing small sites under the assumption that ROIs share a common prior), "
            "and then shifts and divides each feature independently.\n"
            "• Panel 1 shows what ComBat does VERY well: every 1D histogram lines up cleanly.\n"
            "• Panel 2 shows the mathematical limit: in matrix form, ComBat multiplies residuals by a DIAGONAL matrix diag(1/δ̂*_(s,p)). "
            "Stretching X and Y along the coordinate axes can NEVER rotate an ellipse — so Site B's negative cross-ROI tilt (r = −0.49) remains completely unchanged."
        ),
        # Slide 11
        (
            "CONTRAST 1 — Raw vs. ComBat vs. toho (BW-OT) (~45 sec)\n"
            "• Here are all three views side-by-side on the exact same biology-adjusted data.\n"
            "• In the middle panel (Standard ComBat), all three ellipses are centered at the same point and have the same X and Y widths — "
            "yet you can see the X-shaped clash immediately: blue (+0.81) and teal (+0.59) tilt up-right while orange (−0.49) still tilts down-right! "
            "A random forest or SVM trained downstream can still easily classify which scanner a scan came from.\n"
            "• In the right panel (toho BW-OT), the full P×P SPD matrix A_s aligns means, variances, AND cross-feature correlations jointly, "
            "collapsing multivariate site detectability while keeping biological structure intact."
        ),
        # Slide 12
        (
            "HOW PCNTOOLKIT (BAYESIAN HBR) CORRECTS FEATURES & CONTRAST 2 (~60 sec)\n"
            "• PCNtoolkit's Hierarchical Bayesian Regression (HBR) solves a genuinely different problem and produces a different output space.\n"
            "• Left panel: For each ROI independently, HBR runs Bayesian inference (MCMC or variational inference) to estimate a smooth lifespan curve f_p(age) "
            "plus hierarchical site random intercepts/slopes and heteroscedastic or non-Gaussian SHASH variance. Instead of returning a corrected brain volume in cm³, "
            "it maps Subject i* to a site-adjusted normative centile / scalar z-score (here z₁(i*) = +1.93 relative to Site B's orange band).\n"
            "• For brand-new sites, PCNtoolkit's Mode B uses Bayesian updating on ~15–25+ calibration scans to adapt site posteriors.\n"
            "• Right panel: toho operates in milliseconds on the ENTIRE P-dimensional feature vector jointly and returns harmonized data in original native units, ready for any downstream ML, PCA, clustering, or regression. "
            "The two paradigms are complementary: use PCNtoolkit when per-ROI normative centiles and Bayesian posterior uncertainty are your endpoint; use toho when you need fast, multivariate harmonized tables."
        ),
        # Slide 13
        (
            "COMPARISON MATRIX — Choosing the Right Tool (~40 sec)\n"
            "• Quick synthesis table comparing Standard ComBat, PCNtoolkit (HBR), and toho (BW-OT) across six practical criteria.\n"
            "• Key takeaways: (1) Only toho aligns full P×P multivariate covariance; (2) ComBat and toho both run in ~0.1–0.2 seconds and need NO pre-trained weights, "
            "whereas PCNtoolkit often leverages large pre-trained Lifespan Brain Charts or takes minutes–hours of MCMC per cohort; "
            "(3) toho gives native sklearn fit/transform with closed-form millisecond unseen-site onboarding."
        ),
        # Slide 14
        (
            "EXTENSIONS DEEP-DIVE 1 — Shrink-Quantile & BW-OT-LS (~50 sec)\n"
            "• Everything we've covered so far is base affine BW-OT. Because the 4-stage pipeline is modular, toho extends cleanly with single flags.\n"
            "• Left (Shrink-Quantile + BW-OT, quantile_pre='auto'): Real neuroimaging and omics features are often skewed or heavy-tailed. "
            "When a site has n ≥ 25 and excess skewness ≥ 0.35, toho applies a monotone Empirical-Bayes shrunk 1D Wasserstein-1 quantile map before BW-OT (shrunk toward the barycenter shape by w_s = n_s/(n_s+25)), "
            "while automatically skipping small-N sites so they never overfit.\n"
            "• Right (Heteroscedastic BW-OT-LS, heteroscedastic=True): Biological variance often grows across the lifespan (notice the widening purple fan with age). "
            "Inspired by ComBatLS, BW-OT-LS fits a closed-form Ridge B-spline log-scale model σ̂_p(C), whitens before OT, and restores biological variance after — ~50× faster than iterative GAMLSS."
        ),
        # Slide 15
        (
            "EXTENSIONS DEEP-DIVE 2 — Longitudinal LME & Continuous IQMs (~50 sec)\n"
            "• Left (Longitudinal BW-OT, subject_col='subject_id'): In repeated-measures or traveling-subject cohorts, passing subject_col (and optional random_slope_col with exact Profile REML) "
            "separates individual baselines and slopes from scanner shifts. Look at Subject i* (magenta): the dashed line jumps artificially at Visit 3 due to a mid-study scanner upgrade, "
            "while the solid harmonized line recovers the smooth true trajectory. The effect of a new subject is predicted from its own visits with the frozen model, so no test data enter the fit.\n"
            "• Right (Continuous Acquisition Drift, nuisance_cols): Inspired by BARTharm, when scanner IDs are missing or drift continuously with motion/CNR/SNR IQMs, "
            "toho fits a continuous spline nuisance model orthogonalized against protected biology (Frisch-Waugh-Lovell), regularized via downdated Leave-One-Site-Out CV, "
            "and protected by Mahalanobis OOD damping for unseen scanners."
        ),
        # Slide 16
        (
            "EXTENSIONS DEEP-DIVE 3 — Unseen Sites, Domains, Multi-Batch & Federated (~50 sec)\n"
            "• Left figure: On a frozen model, calling adapt_unseen_site(cal_df) on a brand-new hospital requires ZERO access to original training sites. "
            "Even 3–4 scans correct the mean shift; 5–20 scans align covariance smoothly via double shrinkage; and ≥25 scans also register shrunk quantile knots.\n"
            "• Right figure (domain_mode='auto'): Standard linear harmonization can push non-negative lesion loads below zero (25.5% negative in the orange histogram!). "
            "Wrapping BW-OT in bijective softplus/log/logit outer links guarantees strictly 0.0% impossible values while staying analytically invertible.\n"
            "• Bottom-right cards: Passing multiple batch columns (e.g., ['vendor', 'site_id']) auto-detects nested hierarchies (Hierarchical BW-OT with EB vendor mean & covariance priors) vs. crossed designs; "
            "and fit_federated() is an experimental proof of concept that fits BW-OT from per-site summary statistics in 2 rounds. It is not a vetted privacy tool."
        ),
        # Slide 17
        (
            "PRACTICAL DEPLOYMENT — Pre-Trained Weights vs. Fit-From-Scratch (~45 sec)\n"
            "• To answer the practical deployment question explicitly: NO pre-trained models or external weights are required to use toho.\n"
            "• Workflow A (most common): You already have a merged multi-site DataFrame — just fit and transform it directly in ~0.1 seconds (or wrap inside an sklearn cross-validation Pipeline).\n"
            "• Workflow B (reusable .toho weights): If you WANT a canonical reference model for future studies or incoming hospitals, fit once on your consortium, "
            "save a tiny pickle-free .toho file (just KB–MB), and reuse it with .transform() or .adapt_unseen_site().\n"
            "• Workflow C (federated): If privacy policies forbid merging DataFrames centrally, fit_federated() shows how to fit across sites from summary statistics. It is experimental and needs a privacy review before real use."
        ),
        # Slide 18
        (
            "DATA & SAMPLE-SIZE REQUIREMENTS (~50 sec)\n"
            "• Here are the concrete sample-size thresholds built directly into toho's guardrails so you know what to expect on your own cohort:\n"
            "• Training from scratch: Ideally ≥2 sites, total N ≥ max(50, 2P), and ~15–25+ scans per major hub site with overlapping Age/Sex distributions so biological slopes β̂ are well-identified. "
            "Small spoke sites (n = 5–24) and even ultra-small sites (n = 1–4) are handled safely alongside larger sites via double shrinkage and automatic quantile skipping.\n"
            "• Adapting a brand-new site onto a frozen .toho model: 5–20 local calibration scans is the sweet spot (3–4 already fixes mean shifts; ≥25 unlocks quantiles; 0 scans works only if you have continuous IQMs or a known vendor hierarchy).\n"
            "• Always finish by running audit_harmonization() to verify Site η², out-of-sample RF site AUC, biological preservation, and any small-N warnings."
        ),
    ]
    assert len(speaker_notes) == len(prs.slides)
    for sl, note_txt in zip(prs.slides, speaker_notes, strict=True):
        notes_slide = sl.notes_slide
        tf_notes = notes_slide.notes_text_frame
        tf_notes.text = note_txt

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved expanded PowerPoint deck ({total} slides with speaker notes) to {OUT_PPTX}")


if __name__ == "__main__":
    build_deck()
