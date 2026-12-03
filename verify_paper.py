"""Render every paper page with Poppler and save a contact sheet for visual QA."""
import argparse
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw
from pypdf import PdfReader
import qa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poppler", required=True, help="Directory containing pdftoppm executable")
    args = parser.parse_args()
    record = qa.read(qa.ROOT / "paper/build_record.json")
    source = qa.ROOT / record["pdf"]
    target = qa.ROOT / "tmp/pdfs/paper-qa"
    target.mkdir(parents=True, exist_ok=True)
    renderer = Path(args.poppler) / ("pdftoppm.exe" if qa.platform.system() == "Windows" else "pdftoppm")
    subprocess.run([str(renderer), "-r", "115", "-png", str(source), str(target / "page")], check=True)
    paths = sorted(target.glob("page-*.png"), key=lambda p: int(p.stem.split("-")[-1]))
    assert len(paths) == record["pages"]
    sheet = Image.new("RGB", (1280, 3 * 590), "#d9dee5")
    draw = ImageDraw.Draw(sheet)
    for i, path in enumerate(paths):
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((406, 550))
            x, y = (i % 3) * 426 + 10, (i // 3) * 590 + 28
            sheet.paste(im, (x, y))
            draw.text((x, y-20), f"Page {i+1}", fill="black")
    sheet.save(target / "contact-sheet.png")
    reader = PdfReader(source)
    qa.write(target / "text_check.json", {"pages":len(paths), "main_text_pages":record["main_text_pages"],
        "page_word_counts":[len((p.extract_text() or "").split()) for p in reader.pages],
        "pdf_sha256":qa.digest(source), "visual_review":"pending"})
    print(str(target / "contact-sheet.png"))


if __name__ == "__main__":
    main()
