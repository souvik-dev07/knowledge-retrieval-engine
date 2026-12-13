"""Verify physical blank sheets and folio-only pages against their visible marks."""

from io import BytesIO
from math import ceil, floor
from subprocess import SubprocessError

from PIL import Image
from pypdf import PdfReader

from phase1.repair.structure.source_words import visible_words
from phase1.repair.vision.rendering import CropRequest, render_page_crops


def verified_page_disposition(source, number):
    if source.source_pdf is None:
        return None
    try:
        page = PdfReader(source.source_pdf).pages[number-1]
        if page.get("/Annots") or list(page.images):
            return None
        contents = page.get_contents()
        if contents is None or not contents.get_data().strip():
            return "verified_blank"
        resolved = visible_words(source.source_pdf, number)
        if resolved is None:
            return None
        width, height, words = resolved
        if words and (len(words) != 1 or words[0].text != str(number)
                      or words[0].y < height * .92 and words[0].y + words[0].height > height * .08):
            return None
        crops, _ = render_page_crops(
            source.source_pdf, number, source.physical_pages[number], [CropRequest("page", None)],
            dpi=100, max_decoded_pixels=3_000_000, timeout_s=8,
        )
        with Image.open(BytesIO(crops["page"].image_bytes)) as raster:
            gray = raster.convert("L")
        if words:
            word = words[0]
            x, y = gray.width / width, gray.height / height
            box = (floor(word.x*x)-2, floor(word.y*y)-2,
                   ceil(word.right*x)+2, ceil((word.y+word.height)*y)+2)
            if gray.crop(box).getextrema()[0] >= 250:
                return None
            gray.paste(255, box)
        if gray.getextrema()[0] >= 250:
            return "verified_page_furniture" if words else "verified_blank"
    except (IndexError, KeyError, OSError, RuntimeError, SubprocessError, ValueError):
        return None
    return None
