"""Full caption glyphs must survive small geometric clipping."""
from phase1.publication.source_visuals import bind_source_figures
from phase1.repair.structure.layout import PageLayout, SourceText


def _blocks(text, *, old=False):
    figure = {"id": "image", "type": "image", "page": 1, "bbox": [10, 105, 150, 180]}
    caption = {"id": "caption", "type": "caption", "page": 1, "bbox": [20, 70, 120, 100],
               "content": text, "locator": [1]}
    if old:
        caption["caption_provenance"] = "source_caption_geometry"
    return [figure, caption]


def test_full_caption_survives_subpoint_clipped_first_line_and_preserves_native_text():
    layout = PageLayout(200, ((SourceText("Figure 3.",20,100,37,10),
                               SourceText("A complete study.",57,100,65.2,10)),
                              (SourceText("Source records reviewed.",20,115,99,10),)))
    full = "Figure 3. A complete study.\nSource records reviewed."
    blocks = _blocks(full)
    out = bind_source_figures(blocks, lambda _:layout)
    assert out[0]["caption"] == " ".join(full.split())
    assert out[1]["content"] == full
    assert out[1]["bbox"][2] == 122.2
    assert out[1]["caption_native_proof_required"]
    assert out[1]["caption_provenance"] == "source_caption_geometry"


def test_misleading_prefix_and_adjacent_extra_text_are_not_complete_caption():
    blocks = _blocks("Figure 3. The complete claim. Source records reviewed.", old=True)
    layout = PageLayout(200, ((SourceText("Figure 3.",20,100,37,10),),
                             (SourceText("Source records reviewed.",20,115,99,10),)))
    out = bind_source_figures(blocks, lambda _:layout)
    assert "caption" not in out[0]
    assert out[1]["content"] == "Figure 3. The complete claim. Source records reviewed."
    assert out[1]["proof_scope"] == "discovery_only"
    assert "caption_provenance" not in out[1]


def test_never_expand_to_large_adjacent_region_to_make_false_match():
    blocks = _blocks("Figure 3. A complete study.")
    layout = PageLayout(200, ((SourceText("Figure 3.",20,100,37,10),
                               SourceText("A complete study.",57,100,90,10)),))
    out = bind_source_figures(blocks, lambda _:layout)
    assert "caption" not in out[0]
    assert out[1]["proof_scope"] == "discovery_only"
