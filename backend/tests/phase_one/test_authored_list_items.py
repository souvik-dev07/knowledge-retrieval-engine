"""Independent authored tagged-PDF tests, no model or benchmark data."""
from functools import cache

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (ArrayObject, DecodedStreamObject, DictionaryObject, NameObject,
                           NumberObject, NullObject)
from phase1.publication.authored_list_items import source_list_items
from phase1.publication.native_source_binding import glyphs, recover_native_cell_prose
from phase1.repair.structure.layout import SourceText


def node(**kwargs):
    return DictionaryObject({NameObject('/'+k):v for k,v in kwargs.items()})


def name(x):return NameObject('/'+x)
def num(x):return NumberObject(x)
def arr(*xs):return ArrayObject(list(xs))


def text_ops(lines, mcid=0):
    lines=[line.replace('\\','\\\\').replace('(','\\(').replace(')','\\)') for line in lines]
    return ('/Span <</MCID %d>> BDC BT /F1 12 Tf 15 TL 30 180 Td ' % mcid
            + ' T* '.join('('+line+') Tj' for line in lines) + ' ET EMC\n').encode()


def make_pdf(tmp_path, lines, *, case='positive'):
    writer=PdfWriter();page=writer.add_blank_page(width=600,height=250)
    font=writer._add_object(node(Type=name('Font'),Subtype=name('Type1'),BaseFont=name('Helvetica')))
    def set_page(current, raw, key):
        stream=DecodedStreamObject();stream.set_data(raw)
        current[name('Contents')]=writer._add_object(stream)
        current[name('Resources')]=node(Font=node(F1=font))
        current[name('StructParents')]=num(key)
    raw=text_ops(lines)
    if case=='repeated_mcid':raw+=text_ops(['Other words from a second marked segment.'])
    if case=='nested_marked':raw=b'/Span <</MCID 1>> BDC\n'+raw+b'EMC\n'
    set_page(page,raw,0)
    second=None
    if case in {'duplicate_page','cross_page'}:
        second=writer.add_blank_page(width=600,height=250)
        set_page(second,text_ops(lines if case=='duplicate_page' else ['A different page.']),1)
    root=writer._add_object(node(Type=name('StructTreeRoot')))
    document=writer._add_object(node(S=name('Document'),P=root))
    outer=writer._add_object(node(S=name('L'),P=document,Pg=page.indirect_reference))
    li=writer._add_object(node(S=name('LI'),P=outer,Pg=page.indirect_reference))
    leaf_page=second if case=='cross_page' else page
    leaf=writer._add_object(node(S=name('LBody'),P=li,Pg=leaf_page.indirect_reference,K=num(0)))
    li.get_object()[name('K')]=leaf
    if case=='nested_list':
        parent_li=writer._add_object(node(S=name('LI'),P=outer,Pg=page.indirect_reference))
        inner=writer._add_object(node(S=name('L'),P=parent_li,K=li,Pg=page.indirect_reference))
        parent_li.get_object()[name('K')]=inner
        li.get_object()[name('P')]=inner
        outer.get_object()[name('K')]=parent_li
    else:outer.get_object()[name('K')]=li
    document.get_object()[name('K')]=outer
    root.get_object()[name('K')]=document
    owner=li if case=='wrong_parent_tree' else leaf
    n=arr(num(0),arr(owner))
    if second is not None:n.extend([num(1),arr(leaf if case=='cross_page' else NullObject())])
    root.get_object()[name('ParentTree')]=writer._add_object(node(Nums=n))
    writer._root_object[name('StructTreeRoot')]=root
    path=tmp_path/'tagged.pdf';writer.write(path)
    reader=PdfReader(path)
    @cache
    def page_text(page):return reader.pages[page-1].extract_text() or ''
    return reader,page_text


def native_child(text):
    words=[SourceText(word,11+i*3,11,2,4) for i,word in enumerate(text.split())]
    child={'type':'list item','content':text,'bounding box':[10,80,350,90],'page number':1}
    cell={'row number':1,'column number':1,'page number':1,'bounding box':[10,75,355,95],
          'kids':[{'type':'list','list items':[child]}]}
    table={'id':'grid','type':'table','page':1,'bbox':[5,70,360,98],'rows':[{'cells':[cell]}]}
    return table,(400,100,words)


LINES=['Maintain a separate copy of all important documents in a secure location.',
       '(Except where separate written authorization permits shared access)']


def test_authored_whole_multiline_child_preserves_qualifier(tmp_path):
    r,text=make_pdf(tmp_path,LINES)
    raw=text(1).strip();proofs=source_list_items(r,text)
    assert (1,glyphs(raw)) in proofs
    assert proofs[(1,glyphs(raw))]['mcids']==[0]
    table,positions=native_child(raw)
    before=recover_native_cell_prose(table,positions,text(1))
    assert any(b['proof_scope']=='literal_only' for b in before)
    after=recover_native_cell_prose(table,positions,text(1),authored_items=proofs)
    assert len(after)==1 and after[0]['proof_scope']=='claim'
    assert after[0]['content']==raw and raw.endswith(LINES[-1])
    a,b=after[0]['physical_page_text_offsets'];assert text(1)[a:b]==raw
    assert after[0]['authored_list_item_proof']['kind']=='original_pdf_authored_list_item_v1'
    # The independent ODL child contains just a parenthetical/trailing fragment;
    # it is a physical substring but not the original authored whole item.
    truncated,positions=native_child(LINES[-1])
    truncated_blocks=recover_native_cell_prose(truncated,positions,text(1),authored_items=proofs)
    assert all(b['proof_scope']=='literal_only' and 'authored_list_item_proof' not in b for b in truncated_blocks)


@pytest.mark.parametrize('case',['nested_list','nested_marked','cross_page','duplicate_page','repeated_mcid','wrong_parent_tree'])
def test_ambiguous_or_nonisolated_pdf_structure_remains_unattested(tmp_path,case):
    r,text=make_pdf(tmp_path,LINES,case=case)
    assert source_list_items(r,text)=={}


@pytest.mark.parametrize('lines',[['Additional authorization of sensitive documents is required except when'],
                                  ['to the relevant person responsible for reviewing each of these documents.'],
                                  ['(Only a parenthetical description without a complete underlying sentence)'],
                                  ['1. Review every approved record in the project before distributing copies;'],
                                  ['1. a separate archive storing all authorized records for the team; and']])
def test_authored_fragment_does_not_become_prose_proof(tmp_path,lines):
    r,text=make_pdf(tmp_path,lines)
    assert source_list_items(r,text)=={}
