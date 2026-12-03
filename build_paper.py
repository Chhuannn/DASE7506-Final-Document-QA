"""Build English paper PDF and standalone figures from the frozen experiment."""
from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from xml.sax.saxutils import escape
import json
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, Image, Preformatted

import qa

ROOT = qa.ROOT
PAPER = ROOT / "paper"
FIGURES = PAPER / "figures"
OUTPUT = ROOT / "output/pdf"


def figures(summary, analysis):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42})
    ks = [1, 3, 5]
    cs = [summary["conditions"][f"top{k}"] for k in ks]
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.65), layout="constrained")
    for key, label, color, marker in [("retrieval_hit_rate", "Source recall", "#2f7d57", "^"),
            ("f1", "Token F1", "#385e9d", "s"), ("em", "Exact Match", "#a54c33", "o")]:
        axes[0].plot(ks, [c[key] for c in cs], label=label, color=color, marker=marker, linewidth=1.7)
    axes[0].set(xlabel="Retrieved paragraphs (k)", ylabel="Score (%)", ylim=(0, 100), xticks=ks,
        title="(a) Evidence coverage and answer quality")
    axes[0].grid(axis="y", alpha=.2)
    axes[0].legend(loc="lower right", frameon=False)
    bars = axes[1].bar([str(k) for k in ks], [c["mean_input_tokens"] for c in cs], color="#385e9d", width=.58)
    axes[1].bar_label(bars, labels=[f"{c['mean_input_tokens']:.0f}" for c in cs], padding=3, fontsize=8)
    axes[1].set(xlabel="Retrieved paragraphs (k)", ylabel="Mean input tokens", ylim=(0, 1250),
        title="(b) Prompt cost")
    axes[1].grid(axis="y", alpha=.2)
    for suffix in ["png", "pdf"]:
        fig.savefig(FIGURES / f"quality_cost.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    comparisons = analysis["comparisons"]
    fig, ax = plt.subplots(figsize=(7, 2.0), layout="constrained")
    for i, comp in enumerate(comparisons):
        data = comp["paired"]["em"]
        mean, (low, high) = data["difference_pp"], data["ci95_pp"]
        ax.errorbar(mean, i, xerr=[[mean-low], [high-mean]], fmt="o", capsize=3,
            color="#385e9d" if comp["primary"] else "#7b7b7b", linewidth=1.6, markersize=4)
        ax.text(high + 1, i, f"{mean:+.1f} [{low:+.1f}, {high:+.1f}]", va="center", fontsize=8)
    ax.axvline(0, color="#555555", linewidth=.8, linestyle="--")
    labels = [f"{c['from']} -> {c['to']}" + (" (secondary)" if not c["primary"] else "") for c in comparisons]
    ax.set(yticks=list(range(len(comparisons))), yticklabels=labels, xlabel="EM difference (percentage points)", xlim=(-14, 78))
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.15)
    for suffix in ["png", "pdf"]:
        fig.savefig(FIGURES / f"paired_intervals.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build():
    metadata = qa.read(ROOT / "paper_metadata.json")
    cfg = qa.config()
    plan = qa.read(ROOT / "formal_plan.json")
    summary = qa.read(ROOT / "runs/formal/summary.json")
    analysis = qa.read(ROOT / "runs/formal/analysis/results.json")
    audit = qa.read(ROOT / "runs/formal/analysis/citation_review_ai_summary.json")
    diagnostics = qa.read(ROOT / "runs/formal/analysis/error_diagnostics.json")
    assert qa.digest(ROOT / "qa.py") == plan["code_sha256"]
    assert qa.digest(ROOT / "config.json") == plan["config_sha256"]
    assert qa.digest(ROOT / "runs/formal/predictions.jsonl") == analysis["prediction_sha256"] == audit["predictions_sha256"]
    assert analysis["n_calls"] == 1000 and analysis["n_questions"] == 200
    assert audit["total_counts"] == {"supported": 36, "unsupported": 22, "unclear": 2}
    assert diagnostics["same_top1_source_hit_questions"]["n"] == 162
    figures(summary, analysis)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    draft = metadata.get("submission_status") != "approved_for_submission"
    name = f"DASE7506_{metadata['student_id']}_{metadata['author'].replace(' ', '_')}" + ("_DRAFT" if draft else "") + ".pdf"
    destination = OUTPUT / name
    styles = {
        "body": ParagraphStyle("Body", fontName="Times-Roman", fontSize=10.2, leading=13.15,
            alignment=TA_JUSTIFY, spaceAfter=6),
        "heading": ParagraphStyle("Heading", fontName="Times-Bold", fontSize=12.2, leading=15,
            spaceBefore=9, spaceAfter=5, keepWithNext=True),
        "subheading": ParagraphStyle("Subheading", fontName="Times-Bold", fontSize=10.7, leading=13.2,
            spaceBefore=6, spaceAfter=4, keepWithNext=True),
        "title": ParagraphStyle("Title", fontName="Times-Bold", fontSize=17.2, leading=20.2,
            alignment=TA_CENTER, spaceAfter=10),
        "author": ParagraphStyle("Author", fontName="Times-Roman", fontSize=10.5, leading=14,
            alignment=TA_CENTER, spaceAfter=8),
        "caption": ParagraphStyle("Caption", fontName="Times-Italic", fontSize=8.8, leading=10.8, spaceAfter=7),
        "reference": ParagraphStyle("Reference", fontName="Times-Roman", fontSize=9.5, leading=12,
            spaceAfter=9, splitLongWords=True),
        "table": ParagraphStyle("Table", fontName="Times-Roman", fontSize=9.1, leading=11),
        "table_head": ParagraphStyle("TableHead", fontName="Times-Bold", fontSize=8.9, leading=10.6),
        "code": ParagraphStyle("Code", fontName="Courier", fontSize=8.2, leading=10, spaceAfter=7,
            leftIndent=7, borderPadding=5),
    }
    width = letter[0] - 108
    def table(rows, widths, numeric=True):
        cells = [[Paragraph(str(v), styles["table_head"] if i == 0 else styles["table"]) for v in row] for i, row in enumerate(rows)]
        obj = Table(cells, colWidths=widths, hAlign="LEFT", repeatRows=1)
        commands = [("VALIGN", (0,0), (-1,-1), "TOP"), ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#edf1f5")),
            ("LINEBELOW", (0,0), (-1,0), .7, colors.HexColor("#596779")),
            ("LINEBELOW", (0,-1), (-1,-1), .5, colors.HexColor("#596779")),
            ("LEFTPADDING", (0,0), (-1,-1), 5), ("RIGHTPADDING", (0,0), (-1,-1), 5),
            ("TOPPADDING", (0,0), (-1,-1), 5), ("BOTTOMPADDING", (0,0), (-1,-1), 5)]
        if numeric:
            commands.append(("ALIGN", (1,1), (-1,-1), "RIGHT"))
        obj.setStyle(TableStyle(commands))
        return obj
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Times-Roman", 8)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawString(54, 765, f"DASE7506 | {metadata['author']} | {metadata['student_id']}")
        draft_label = "DRAFT: author review pending" if metadata["repository_url"] else "DRAFT: repository URL pending"
        canvas.drawRightString(558, 765, draft_label if draft else "Research project")
        canvas.drawCentredString(306, 29, str(doc.page))
        canvas.restoreState()
    doc = SimpleDocTemplate(str(destination), pagesize=letter, rightMargin=54, leftMargin=54,
        topMargin=45, bottomMargin=47, title=metadata["title"], author=metadata["author"],
        subject="DASE7506 Final Research Project - Document Question Answering")
    content = qa.read(PAPER / "content.json")
    story = []
    for page_number, page in enumerate(content["pages"]):
        if page_number:
            story.append(PageBreak())
        for block in page["blocks"]:
            kind = block["type"]
            if kind == "title":
                story.append(Paragraph(escape(metadata["title"]), styles["title"]))
                story.append(Paragraph(f"{metadata['author']}<br/>Student ID: {metadata['student_id']}<br/>DASE7506 Final Research Project", styles["author"]))
            elif kind in ["p", "heading", "subheading", "caption", "reference"]:
                story.append(Paragraph(block["text"], styles["body"] if kind == "p" else styles[kind]))
            elif kind == "repository":
                text = (f"<b>Public repository:</b> {escape(metadata['repository_url'])}" if metadata["repository_url"] else
                    "<b>Public repository:</b> TO BE ADDED AFTER AUTHOR UPLOAD (required before submission).")
                story.append(Paragraph(text, styles["body"]))
            elif kind == "code":
                story.append(Preformatted(block["text"], styles["code"]))
            elif kind == "figure":
                from PIL import Image as PILImage
                with PILImage.open(FIGURES / block["file"]) as im:
                    w, h = im.size
                image_height = min(block["height"], width * h / w)
                story.append(Image(str(FIGURES / block["file"]), width=image_height*w/h, height=image_height, hAlign="CENTER"))
                story.append(Spacer(1, 3))
            elif kind == "config_table":
                rows = [["Setting", "Frozen value"], ["Reader", "qwen2.5:1.5b-instruct; Q4_K_M; 1,543,714,304 parameters"],
                    ["Runtime / device", "Ollama 0.5.10; CPU only; 8 threads"], ["Temperature / seed", "0 / 20261203"],
                    ["Context / output limit", "16,384 / 128 tokens"], ["Repeat penalty", "1.0"],
                    ["Conditions", "No passages; Top 1; Top 3; Top 5; annotated source"]]
                story.append(table(rows, [130, width-130], False))
                story.append(Spacer(1, 6))
            elif kind == "main_table":
                rows = [["Condition", "EM", "F1", "Recall", "Input", "Output", "Time"]]
                for c, s in summary["conditions"].items():
                    label = {"closed":"No passages","top1":"Top 1","top3":"Top 3","top5":"Top 5","oracle":"Annotated source"}[c]
                    rows.append([label, f"{s['em']:.1f}", f"{s['f1']:.1f}", "-" if s["retrieval_hit_rate"] is None else f"{s['retrieval_hit_rate']:.1f}",
                        f"{s['mean_input_tokens']:.1f}", f"{s['mean_output_tokens']:.2f}", f"{s['mean_seconds']:.2f}"])
                story.append(table(rows, [144,48,48,54,74,72,64]))
            elif kind == "comparison_table":
                rows = [["Comparison", "EM change [95% interval]", "F1 change [95% interval]"]]
                for c in analysis["comparisons"]:
                    a, b = c["paired"]["em"], c["paired"]["f1"]
                    rows.append([f"{c['from']} -&gt; {c['to']}" + (" (secondary)" if not c["primary"] else ""),
                        f"{a['difference_pp']:+.2f} [{a['ci95_pp'][0]:+.2f}, {a['ci95_pp'][1]:+.2f}]",
                        f"{b['difference_pp']:+.2f} [{b['ci95_pp'][0]:+.2f}, {b['ci95_pp'][1]:+.2f}]"])
                story.append(table(rows, [160,172,172]))
            elif kind == "citation_id_table":
                rows = [["Condition", "Valid nonempty ID / 200", "Original source ID / 200"]]
                for c, s in analysis["retrieval_breakdown"].items():
                    rows.append([c, f"{s['valid_citation_id_n']} ({s['valid_citation_id_n']/2:.1f}%)", f"{s['citation_matches_source_n']} ({s['citation_matches_source_n']/2:.1f}%)"])
                story.append(table(rows, [120,192,192]))
            elif kind == "review_table":
                rows = [["Condition", "Supported", "Unsupported", "Unclear"]]
                for c, counts in audit["counts"].items():
                    rows.append([c, f"{counts.get('supported',0)}/20", f"{counts.get('unsupported',0)}/20", f"{counts.get('unclear',0)}/20"])
                story.append(table(rows, [120,128,128,128]))
            elif kind == "system_prompt":
                story.append(Paragraph(escape(cfg["system_prompt"]), styles["body"]))
            elif kind == "hashes":
                lock = qa.read(ROOT / "data_lock.json")
                fields = [("Model digest", plan["model_digest"]), ("SQuAD dev SHA-256", lock["source_sha256"]),
                    ("Experiment code SHA-256", plan["code_sha256"]), ("Configuration SHA-256", plan["config_sha256"]),
                    ("Formal predictions SHA-256", analysis["prediction_sha256"])]
                text = "\n".join(label + ":\n" + value for label, value in fields)
                story.append(Preformatted(text, ParagraphStyle("Hashes", parent=styles["code"], fontSize=7.6, leading=9)))
            else:
                raise ValueError(kind)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    reader = PdfReader(destination)
    texts = [p.extract_text() or "" for p in reader.pages]
    first_appendix = next(page["blocks"][0]["text"] for page in content["pages"] if page["kind"] != "main")
    appendix_page = next(i + 1 for i, text in enumerate(texts) if first_appendix in text)
    main_pages = appendix_page - 1
    assert main_pages <= 8, f"Main text exceeds limit: {main_pages}"
    assert metadata["student_id"] in texts[0] and metadata["author"] in texts[0]
    assert "53.5" in "\n".join(texts) and "65.5" in "\n".join(texts)
    assert not any("\ufffd" in text or "\u25a0" in text for text in texts), "PDF contains replacement/unsupported glyph markers"
    dependencies = {name: version(name) for name in ["reportlab", "matplotlib", "pypdf", "Pillow"]}
    qa.write(PAPER / "build_record.json", {"created_utc":qa.now(), "pdf":str(destination.relative_to(ROOT)),
        "pages":len(reader.pages), "main_text_pages":main_pages, "draft":draft,
        "python":sys.version, "dependencies":dependencies, "source_sha256":qa.digest(PAPER / "content.json"),
        "predictions_sha256":analysis["prediction_sha256"], "independent_human_citation_review":False})
    (ROOT / "requirements-paper.txt").write_text("# Optional PDF/figure dependencies; core experiment needs none.\n" +
        "".join(f"{name}=={v}\n" for name,v in dependencies.items()), encoding="utf-8")
    print(json.dumps({"pdf":str(destination), "pages":len(reader.pages), "main_text_pages":main_pages, "draft":draft}, indent=2))


if __name__ == "__main__":
    build()
