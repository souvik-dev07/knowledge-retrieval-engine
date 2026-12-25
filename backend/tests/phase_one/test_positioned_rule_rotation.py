"""Source rules must use the same displayed-page coordinate space as Poppler."""
import pytest
from phase1.repair.structure.positioned_tables import rule_collector


@pytest.mark.parametrize("rotation,start,end,expected", [
    (0, (20, 50), (120, 50), (20, 150, 120)),
    (90, (40, 20), (40, 120), (20, 40, 120)),
    (180, (20, 50), (120, 50), (30, 50, 130)),
    (270, (40, 20), (40, 120), (80, 110, 180)),
])
def test_horizontal_rules_are_display_oriented(rotation,start,end,expected):
    rules, visit = rule_collector(200, page_width=150, rotation=rotation)
    matrix = (1, 0, 0, 1, 0, 0)
    visit(b"m", start, matrix, matrix)
    visit(b"l", end, matrix, matrix)
    visit(b"S", (), matrix, matrix)
    assert rules == [expected]

@pytest.mark.parametrize("rotation,expected",[(0,(230,310)),(90,(310,230)),(180,(230,310)),(270,(310,230))])
def test_poppler_word_dimensions_match_physical_display(tmp_path,rotation,expected):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    from phase1.repair.structure.source_words import visible_words
    writer=PdfWriter();page=writer.add_blank_page(width=230,height=310)
    page[NameObject("/Resources")]=DictionaryObject({NameObject("/Font"):DictionaryObject({
        NameObject("/F1"):DictionaryObject({NameObject("/Subtype"):NameObject("/Type1"),
        NameObject("/BaseFont"):NameObject("/Helvetica")})})})
    content=DecodedStreamObject();content.set_data(b"BT /F1 12 Tf 37 170 Td (Example) Tj ET")
    page[NameObject("/Contents")]=writer._add_object(content)
    page.rotate(rotation)
    path=tmp_path/"source.pdf";writer.write(path)
    result=visible_words(path,1)
    assert result and result[:2]==expected
    assert [w.text for w in result[2]]==["Example"]
