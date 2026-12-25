"""Test-only genuine text layer for synthetic source-backed extraction fixtures."""
from io import BytesIO
from pathlib import Path
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from phase1.repair.structure.source_words import visible_words


def add_printed_text(path: Path, placements):
    """Overlay explicitly specified fixture text without disturbing other pages."""
    original=PdfReader(BytesIO(path.read_bytes()))
    output=PdfWriter()
    for page_number,page in enumerate(original.pages,1):
        if page_number in placements:
            overlay=PdfWriter()
            layer=overlay.add_blank_page(width=float(page.mediabox.width),height=float(page.mediabox.height))
            layer[NameObject("/Resources")]=DictionaryObject({NameObject("/Font"):DictionaryObject({
                NameObject("/Fsrc"):DictionaryObject({NameObject("/Type"):NameObject("/Font"),
                    NameObject("/Subtype"):NameObject("/Type1"),NameObject("/BaseFont"):NameObject("/Helvetica")})})})
            commands=[]
            for text,x,y,size in placements[page_number]:
                escaped=text.replace("\\","\\\\").replace("(","\\(").replace(")","\\)")
                commands.append(f"BT /Fsrc {size} Tf {x} {y} Td ({escaped}) Tj ET")
            stream=DecodedStreamObject()
            stream.set_data("\n".join(commands).encode("latin-1"))
            layer[NameObject("/Contents")]=overlay._add_object(stream)
            buf=BytesIO()
            overlay.write(buf)
            buf.seek(0)
            page.merge_page(PdfReader(buf).pages[0])
        output.add_page(page)
    with path.open("wb") as handle:
        output.write(handle)
    return path


def source_box(path: Path, page: int, text: str):
    """Actual independent positioned words; no guessed bbox in fixture input."""
    _,height,words=visible_words(path,page)
    rows=[]
    for w in sorted(words,key=lambda w:(w.y,w.x)):
        if not rows or abs(w.y-rows[-1][0].y)>2:
            rows.append([])
        rows[-1].append(w)
    matching=[row for row in rows if "".join(w.text for w in row)=="".join(text.split())]
    assert len(matching)==1, "Synthetic printed fixture must have one exact positioned source row"
    row=matching[0]
    return [min(w.x for w in row),height-max(w.y+w.height for w in row),
            max(w.right for w in row),height-min(w.y for w in row)]
