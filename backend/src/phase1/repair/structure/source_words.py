"""Read individual words in the visible PDF page coordinate system."""

import re
import subprocess
from xml.etree import ElementTree

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from phase1.repair.structure.layout import SourceText


def visible_words(pdf, page):
    try:
        result = subprocess.run(
            ["pdftotext", "-cropbox", "-bbox", "-f", str(page), "-l", str(page), str(pdf.resolve()), "-"],
            capture_output=True, check=True, timeout=15,
        )
        xml = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "\ufffd", result.stdout.decode("utf-8"))
        node = ElementTree.fromstring(xml).find(".//{*}page")
        if node is None:
            return None
        words = []
        for word in node.findall("{*}word"):
            x0, y0, x1, y1 = (float(word.attrib[key]) for key in ("xMin", "yMin", "xMax", "yMax"))
            if word.text:
                words.append(SourceText(word.text, x0, y0, x1-x0, y1-y0))
        # Poppler emits display-oriented word positions even when the XML
        # page dimensions are unrotated. Resolve the display size from the
        # physical CropBox, not from the text coordinates.
        physical = PdfReader(str(pdf), strict=False).pages[page - 1]
        width, height = float(physical.cropbox.width), float(physical.cropbox.height)
        if physical.rotation % 360 in (90, 270):
            width, height = height, width
        xml_size = float(node.attrib["width"]), float(node.attrib["height"])
        if not any(abs(a - width) <= 1 and abs(b - height) <= 1
                   for a, b in (xml_size, xml_size[::-1])):
            return None
        if any(w.x < -2 or w.y < -2 or w.right > width + 2 or w.y + w.height > height + 2
               for w in words):
            return None
        return width, height, tuple(words)
    except (OSError, subprocess.SubprocessError, ElementTree.ParseError, KeyError, ValueError, IndexError, PdfReadError):
        return None
