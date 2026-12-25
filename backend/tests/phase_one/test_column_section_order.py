from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject,DictionaryObject,NameObject
from phase1.publication.source_column_order import restore_verified_column_order
from phase1.repair.structure.source_words import visible_words


def test_real_parallel_sections_source_bound_and_no_cross_column_contamination(tmp_path):
    writer=PdfWriter();page=writer.add_blank_page(width=600,height=800)
    page[NameObject('/Resources')]=DictionaryObject({NameObject('/Font'):DictionaryObject({NameObject('/F1'):DictionaryObject({NameObject('/Type'):NameObject('/Font'),NameObject('/Subtype'):NameObject('/Type1'),NameObject('/BaseFont'):NameObject('/Helvetica')})})})
    stream=DecodedStreamObject();stream.set_data(b'''BT /F1 15 Tf 35 700 Td (Northern Shipping Office) Tj ET
BT /F1 15 Tf 325 700 Td (Southern Receiving Office) Tj ET
BT /F1 10 Tf 35 670 Td (Northern staff handle outbound shipments.) Tj ET
BT /F1 10 Tf 325 670 Td (Southern staff review incoming parcels.) Tj ET''')
    page[NameObject('/Contents')]=writer._add_object(stream);pdf=tmp_path/'offices.pdf';writer.write(pdf)
    _,height,words=visible_words(pdf,1);blocks=[]
    for ident,text,x,y,kind in [('lh','Northern Shipping Office',35,700,'heading'),('rh','Southern Receiving Office',325,700,'heading'),('lp','Northern staff handle outbound shipments.',35,670,'paragraph'),('rp','Southern staff review incoming parcels.',325,670,'paragraph')]:
        matched=[w for w in words if x-2<=w.x<x+250 and abs(height-(w.y+w.height/2)-y)<10]
        box=[min(w.x for w in matched),height-max(w.y+w.height for w in matched),max(w.right for w in matched),height-min(w.y for w in matched)]
        blocks.append(dict(id=ident,page=1,type=kind,level=2,content=text,bbox=box))
    result=restore_verified_column_order(blocks,pdf)
    assert [b['id'] for b in result]==['lh','lp','rh','rp']
    assert sorted(b['content'] for b in result)==sorted(b['content'] for b in blocks)
    corrupted=[{**b,'content':'Fabricated content'} if b['id']=='rp' else b for b in blocks]
    assert restore_verified_column_order(corrupted,pdf)==corrupted
