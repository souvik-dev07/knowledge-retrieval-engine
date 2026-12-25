from phase3.structured_grid import _extract_block_grid

def test_source_row_groups_preserve_coordinates_but_do_not_enter_operations():
    block={"id":"grid","type":"table","status":"evidence","page":2,"grid_verified":True,
           "table_provenance":"source_positions","headers":["Item","A","B"],
           "rows":[[{"text":"one"},{"text":"1"},{"text":"2"}],
                   [{"text":"Additional items","colspan":3,"rowspan":1}],
                   [{"text":"two"},{"text":"3"},{"text":"4"}]],
           "non_data_row_numbers":[2]}
    headers,rows=_extract_block_grid(block,"report.pdf",max_rows=10,deadline=None)
    assert headers==("Item","A","B")
    assert [r.row_number for r in rows]==[1,3]
    assert rows[1].cell_coordinates==((3,1,2),(3,2,2),(3,3,2))
    assert _extract_block_grid({**block,"non_data_row_numbers":[1,2]},"report.pdf",max_rows=10,deadline=None)=="invalid_table_row_groups"
    assert _extract_block_grid({**block,"non_data_row_numbers":[]},"report.pdf",max_rows=10,deadline=None)=="table_column_count_mismatch"
    assert _extract_block_grid({**block,"table_provenance":"markdown"},"report.pdf",max_rows=10,deadline=None)=="invalid_table_row_groups"
