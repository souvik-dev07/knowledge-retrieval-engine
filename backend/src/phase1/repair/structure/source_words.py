"""Read individual words in the visible PDF page coordinate system."""

import re
import subprocess
from xml.etree import ElementTree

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
        return float(node.attrib["width"]), float(node.attrib["height"]), tuple(words)
    except (OSError, subprocess.SubprocessError, ElementTree.ParseError, KeyError, ValueError):
        return None
