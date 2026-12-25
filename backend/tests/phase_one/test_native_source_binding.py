from phase1.publication.native_source_binding import physical_text, verify_native_grid
from phase1.repair.structure.layout import SourceText
from copy import deepcopy

def fixture():
    words=[]; rows=[]
    for r in range(1,3):
        row=[]
        for c,t in enumerate(('Part','Value') if r==1 else ('Widget','12'),1):
            x=10+40*(c-1); y=10+20*(r-1)
            words.append(SourceText(t,x+1,y+1,12,5))
            row.append({'row number':r,'column number':c,'row span':1,'column span':1,
                        'page number':1,'bounding box':[x,100-y-15,x+35,100-y],
                        'kids':[{'content':t}]})
        rows.append({'row number':r,'cells':row})
    return {'page':1,'bbox':[10,55,85,90],'number of rows':2,'number of columns':2,'rows':rows},(100,100,words)

def test_exact_native_grid_proof():
    block,positioned=fixture()
    assert verify_native_grid(block,positioned)['grid_verified']
    assert verify_native_grid(block,positioned)['verified_source_word_count']==4

def test_false_cell_or_transposed_relationship_rejected():
    block,positioned=fixture()
    wrong=deepcopy(block);wrong['rows'][1]['cells'][1]['kids'][0]['content']='21'
    assert verify_native_grid(wrong,positioned) is None
    wrong=deepcopy(block);a,b=wrong['rows'][1]['cells'];a['bounding box'],b['bounding box']=b['bounding box'],a['bounding box']
    assert verify_native_grid(wrong,positioned) is None
    wrong=deepcopy(block);wrong['rows'][1]['cells'][0]['column span']=2
    assert verify_native_grid(wrong,positioned) is None

def test_only_unique_contiguous_physical_glyphs():
    text='A long inter-\nnational source example.'
    assert physical_text('A long inter-national source example.',text)[0]==text
    assert physical_text('A long inter-national source example.',text+'\n'+text) is None
    assert physical_text('A long inter-national source altered.',text) is None

def test_literal_physical_row_view_is_source_bound():
    from phase2.embedding.preparation.serializers.evidence import typed_content
    block,positioned=fixture()
    block.update(type='table',**verify_native_grid(block,positioned,'Part Value\nWidget 12'))
    rows=typed_content(block,'test.pdf',None)[2]
    assert rows[1].endswith('Source row: Widget 12')
    wrong=deepcopy(block);wrong['rows'][1]['physical_row_text']='Widget 21'
    assert 'Source row:' not in typed_content(wrong,'test.pdf',None)[2][1]
    duplicate=verify_native_grid(fixture()[0],positioned,'Part Value\nWidget 12\nWidget 12')
    assert 'physical_row_text' not in duplicate['rows'][1]

def test_unverified_grid_does_not_erase_independent_child_prose():
    from phase1.publication.native_source_binding import recover_native_cell_prose
    text="Every registered member receives a separate written confirmation after approval."
    words=[]
    x=11
    for word in text.split():
        words.append(SourceText(word,x,11,2,4));x+=3
    child={'type':'paragraph','content':text,'bounding box':[10,80,60,90],'page number':1}
    cell={'row number':1,'column number':1,'page number':1,'bounding box':[10,75,65,95],
          'kids':[{'type':'list','list items':[child]}]}
    table={'id':'t','type':'table','page':1,'bbox':[5,70,70,98],'rows':[{'cells':[cell]}]}
    output=recover_native_cell_prose(table,(100,100,words),text)
    assert len(output)==1 and output[0]['content']==text
    assert output[0]['native_cell_prose_provenance']=='independent_child_text_only'
    assert 'grid_verified' not in output[0]
    assert recover_native_cell_prose(table,(100,100,words),text+' '+text)==[]
    wrong=deepcopy(table);wrong['rows'][0]['cells'][0]['kids'][0]['list items'][0]['content']=text.replace('approval','rejection')
    assert recover_native_cell_prose(wrong,(100,100,words),text)==[]

def test_complete_prefix_preserves_printed_text_and_rejects_tail():
    from phase1.publication.native_source_binding import complete_source_prefix
    text="Every registered member receives a separate written confirmation after approval."
    assert complete_source_prefix(text+"\nAdditional administrative detail remains incomplete")==text
    assert complete_source_prefix("An incomplete heading with many words but no final punctuation") is None
    assert complete_source_prefix(text)==text
