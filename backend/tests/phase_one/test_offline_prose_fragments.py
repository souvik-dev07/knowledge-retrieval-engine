from pathlib import Path
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from phase1.extraction.offline_pdf import _continuous_prose, extract_positioned_pdf
from phase1.extraction.offline_prose import merge_prose_fragments
from phase2.chunking.service import ContextAwareChunker


def _block(i, text, box):
    return dict(id=str(i), page=1, type='paragraph', content=text, bbox=box,
                locator={'page':1,'flow':i,'block':1}, text_provenance='pdf_text_layer',
                structural_unresolved_reason='offline_text_requires_layout_review')


def test_consecutive_prose_lines_join_without_cross_column_or_gap():
    a=_block(1,'A packaging system delivers sealed containers through its automated', [50,700,400,712])
    b=_block(2,'inspection area and records each verified shipment.', [50,684,330,696])
    c=_block(3,'Another column explains maintenance duties separately.', [340,684,560,696])
    result=merge_prose_fragments([a,b,c],_continuous_prose)
    assert len(result)==2 and len(result[0]['source_fragments'])==2
    assert result[0]['content']==a['content']+'\n'+b['content']
    assert 'structural_unresolved_reason' not in result[0]
    assert result[1]==c
    assert merge_prose_fragments([a,{**b,'bbox':[50,655,330,667]}],_continuous_prose)==[a,{**b,'bbox':[50,655,330,667]}]
    assert merge_prose_fragments([a,{**b,'bbox':[330,684,550,696]}],_continuous_prose)==[a,{**b,'bbox':[330,684,550,696]}]


def test_real_pdf_visual_line_fragments_produce_a_chunk(tmp_path: Path):
    writer=PdfWriter();page=writer.add_blank_page(width=600,height=800)
    page[NameObject('/Resources')]=DictionaryObject({NameObject('/Font'):DictionaryObject({NameObject('/F1'):DictionaryObject({NameObject('/Type'):NameObject('/Font'),NameObject('/Subtype'):NameObject('/Type1'),NameObject('/BaseFont'):NameObject('/Helvetica')})})})
    stream=DecodedStreamObject();stream.set_data(b'''BT /F1 22 Tf 50 740 Td (Packing overview) Tj ET
BT /F1 12 Tf 50 704 Td (A warehouse conveyor carries packaged goods through an inspection station) Tj ET
BT /F1 12 Tf 50 688 Td (where staff review every package before sending it to the loading area.) Tj ET
BT /F1 12 Tf 50 640 Td (CONTROL PANEL) Tj ET''')
    page[NameObject('/Contents')]=writer._add_object(stream);path=tmp_path/'packing.pdf';writer.write(path)
    markdown,raw=extract_positioned_pdf(path);chunked=ContextAwareChunker().chunk(markdown,raw)
    assert any('warehouse conveyor' in b.get('content','') and 'loading area' in b.get('content','') and b['status']=='evidence' for b in chunked['blocks'].values())
    assert chunked['chunks']
    assert any(b['content']=='CONTROL PANEL' and b['status']=='unresolved' for b in chunked['blocks'].values())


def test_sentence_with_printed_reference_suffix_still_counts_as_prose():
    assert _continuous_prose(["The package contains a complete documented statement about the inspection process.[note 4]"])
    assert _continuous_prose(["The package contains a complete documented statement about the inspection process.:12–13"])
    assert not _continuous_prose(["This lengthy sentence introduces an expression without the expression:"])


def test_complete_prefix_survives_incomplete_formula_tail():
    a=_block(1,'An inventory manager records each package before delivery and', [50,700,450,712])
    b=_block(2,'checks that the shipment matches the order. The following calculation', [50,684,450,696])
    c=_block(3,'shows the required numerical expression:',[50,668,300,680])
    output=merge_prose_fragments([a,b,c],_continuous_prose)
    assert len(output)==2
    assert output[0]['content'].endswith('matches the order.')
    assert output[1]['content'].startswith('The following calculation')
    assert 'structural_unresolved_reason' not in output[0]
    assert output[1]['structural_unresolved_reason']=='offline_text_requires_layout_review'
    assert ''.join(x['content'] for x in output).replace('\n','').replace(' ','')==''.join(x['content'] for x in [a,b,c]).replace(' ','')


def test_single_line_can_join_existing_multiline_continuation_by_source_box():
    a=_block(1,'An inspection report contains several documented observations from', [50,700,430,712])
    b=_block(2,'the assembly process. The reviewer records each observation before\nissuing the final report.', [50,668,430,696])
    b['source_line_fragments']=[{'text':b['content'].splitlines()[0],'bbox':[50,684,430,696]},{'text':b['content'].splitlines()[1],'bbox':[50,668,250,680]}]
    result=merge_prose_fragments([a,b],_continuous_prose)
    assert len(result)==1 and result[0]['content']==a['content']+'\n'+b['content']


def test_logical_word_wrap_keeps_printed_hyphen_and_raw_fragments():
    a=_block(1,'An automated assembly machine operates through a high-', [50,700,390,712])
    b=_block(2,'pressure hydraulic circuit under monitored conditions.', [50,684,330,696])
    r=merge_prose_fragments([a,b],_continuous_prose)
    assert len(r)==1 and 'high-pressure' in r[0]['content']
    assert r[0]['source_fragments'][0]['text'].endswith('high-')
    assert r[0]['physical_wrap_offsets']


def test_physical_prose_slice_recovers_exact_wrap_and_checks_fragments():
    import pytest
    from phase1.extraction.offline_prose import physical_prose_slice
    a=_block(1,'A compressor supplies air through a high-', [50,700,390,712])
    b=_block(2,'pressure service line inside the facility.', [50,684,330,696])
    result=merge_prose_fragments([a,b],_continuous_prose)[0]
    text=result['content']
    start=text.index('high-pressure');end=start+len('high-pressure service')
    raw,left,right=physical_prose_slice(result,start,end)
    assert raw=='high-\npressure service' and right-left==len(raw)
    fake={**result,'content':text.replace('service','delivery')}
    with pytest.raises(ValueError):physical_prose_slice(fake,start,end)
    fake={**result,'physical_wrap_offsets':[0]}
    with pytest.raises(ValueError):physical_prose_slice(fake,start,end)
    fake={**result,'source_fragments':[dict(result['source_fragments'][0],locator={'page':99}),result['source_fragments'][1]]}
    with pytest.raises(ValueError):physical_prose_slice(fake,start,end)
