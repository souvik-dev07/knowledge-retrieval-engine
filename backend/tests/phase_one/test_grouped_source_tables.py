from dataclasses import replace
from phase1.repair.structure.layout import PageLayout, SourceText
from phase1.repair.structure.grouped_tables import recover_grouped_grid

def test_grouped_grid_from_source_geometry_and_sparse_values():
    def w(text,x,y,width=12):
        return SourceText(text,x,y,width,8)
    # Two unequally sized groups anchored by their physical underlines.
    rows=[
      [w("Primary",85,46,35),w("Secondary",174,46,45),w("Item",15,47,20)],
      [w("East",65,60),w("West",115,60),w("Low",150,60),w("Mid",180,60),w("High",210,60)],
      [w("Alpha",15,85,25),w("12",65,85),w("14",115,85),w("20",150,85),w("22",180,85),w("24",210,85)],
      [w("Beta",15,99,25),w("11",65,99),w("13",115,99),w("21",150,99),w("23",180,99),w("25",210,99)],
      [w("Gamma",15,113,25),w("7",65,113),w("9",115,113),w("19",180,113),w("20",210,113)],
    ]
    layout=PageLayout(300,(),((10,40,235),(60,55,137),(145,55,232),(10,79,235),(10,130,235)))
    caption={"content":"Table 2. Device measurements","bbox":[12,270,225,285]}
    words=[w for row in rows for w in row]
    grid=recover_grouped_grid(layout,words,caption)
    assert grid and grid.headers==("Item","Primary East","Primary West","Secondary Low","Secondary Mid","Secondary High")
    assert [c.text for c in grid.rows[-1]]==["Gamma","7","9","","19","20"]
    assert [c.colspan for c in grid.header_rows[0]]==[1,2,3]
    assert recover_grouped_grid(layout,[*words,w("91",96,113)],caption) is None
    assert recover_grouped_grid(replace(layout,horizontal_rules=layout.horizontal_rules[:-1]),words,caption) is None
    assert recover_grouped_grid(layout,words,{**caption,"content":"Table 2 shows measurements"}) is None

def test_centered_two_tier_grid_without_group_rules_needs_unique_header_mapping():
    from phase1.repair.structure.grouped_tables import recover_centered_grid
    def row(y,*cells):
        return tuple(SourceText(t,x,y,width,8) for t,x,width in cells)
    rows=(
      row(50,("Flow",79,24),("Pressure",173,35)),
      row(63,("Litres",55,20),("Rate",105,20),("kPa",185,12)),
      row(86,("A",15,15),("11",56,18),("22",106,18),("33",182,18)),
      row(100,("B",15,15),("12",56,18),("23",106,18),("34",182,18)),
    )
    layout=PageLayout(300,rows,((10,78,235),(10,115,235)))
    caption={"content":"Table 4. Output readings","bbox":[12,260,210,275]}
    grid=recover_centered_grid(layout,caption)
    assert grid and grid.headers==("","Flow Litres","Flow Rate","Pressure kPa")
    assert [c.text for c in grid.rows[1]]==["B","12","23","34"]
    assert grid.rows[0][1].bbox
    wrong=replace(layout,rows=(*rows[:1],row(63,("Litres",91,20),("Rate",105,20),("kPa",185,12)),*rows[2:]))
    assert recover_centered_grid(wrong,caption) is None

def test_ruled_table_above_caption_ignores_adjacent_column_prose():
    from phase1.repair.structure.grouped_tables import recover_ruled_grid_above
    def row(y,*cells):
        return tuple(SourceText(t,x,y,width,8) for t,x,width in cells)
    rows=(
        row(52,("irrelevant text",10,85),("Mode",130,20),("Reading",180,25)),
        row(70,("neighboring paragraph",10,85),("Alpha",128,24),("12 ± 1",180,25)),
        row(84,("Beta",130,20),("14 ± 2",180,25)),
        row(116,("Table 8: Measurements.",125,95)),
    )
    layout=PageLayout(300,rows,((120,45,220),(120,66,220),(120,105,220)))
    caption={"content":"Table 8: Measurements.","bbox":[120,176,220,184]}
    grid=recover_ruled_grid_above(layout,caption)
    assert grid and grid.headers==("Mode","Reading")
    assert [[c.text for c in r] for r in grid.rows]==[["Alpha","12 ± 1"],["Beta","14 ± 2"]]
    assert recover_ruled_grid_above(replace(layout,horizontal_rules=layout.horizontal_rules[:-1]),caption) is None

def test_page_title_bound_only_to_coherent_panels_not_contained_example():
    from phase1.repair.structure.panel_tables import associate_panel_captions
    panels=[{"id":str(i),"page":1,"bbox":[x,100,x+150,610],"grid_verified":True,"headers":["Lower","Upper","Fee"]} for i,x in enumerate((20,185,350))]
    sample={"id":"example","page":1,"bbox":[350,665,500,755],"grid_verified":True,"headers":["Lower","Upper","Fee"]}
    main={"id":"main","page":1,"bbox":[30,720,100,765],"type":"paragraph","content":"Annual Fee Table"}
    example={"id":"sample","page":1,"bbox":[365,735,450,750],"type":"caption","content":"Example Table"}
    associate_panel_captions([*panels,sample],[main,example],page_width=600,page_height=800)
    assert all(p["caption_id"]=="main" for p in panels)
    assert sample.get("caption_id") is None
    for p in panels:p.pop("caption_id")
    another={"id":"other","page":1,"bbox":[185,710,270,750],"type":"caption","content":"Competing Table"}
    associate_panel_captions([*panels,sample],[main,example,another],page_width=600,page_height=800)
    assert all("caption_id" not in p for p in panels)
