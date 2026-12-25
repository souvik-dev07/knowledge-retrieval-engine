"""Citation recovery must preserve the original printed source, not rewrite proof."""
import pytest
from phase3.semantic_candidates import exact_source_span


@pytest.mark.parametrize('physical', ['parti-\ncipants', 'parti-\r\n  cipants', 'parti- \n cipants', 'parti\u00adcipants', 'parti\u00ad\ncipants'])
def test_removed_discretionary_hyphen_retains_original_span(physical):
    raw = f'All {physical} received confirmation.'
    a, b = exact_source_span(raw, 'participants received')
    assert raw[a:b] == f'{physical} received'
    assert a == len('All ')


@pytest.mark.parametrize('raw,quote', [
    ('participants received access; partici-\npants received access.', 'participants received access'),
    ('parti-\ncipants received access; partici-\npants received access.', 'participants received access'),
    ('The well-being measure was verified.', 'wellbeing measure'),
    ('The well–\nbeing measure was verified.', 'wellbeing measure'),
    ('The code AB-\n12 changed.', 'AB12'),
    ('The code 10-\n20 changed.', '1020'),
    ('A long-\n\nterm policy existed.', 'longterm policy'),
    ('one one one', 'one one'),
])
def test_unsafe_or_ambiguous_recovery_fails_closed(raw,quote):
    assert exact_source_span(raw,quote) is None


def test_strict_hyphen_preserved_and_typographic_duplicate_deduplicated():
    raw='The non-\nprofit association met.'
    a,b=exact_source_span(raw,'non-profit association')
    assert raw[a:b]=='non-\nprofit association'
    assert exact_source_span('A blue gate opened.','blue gate')==(2,11)
