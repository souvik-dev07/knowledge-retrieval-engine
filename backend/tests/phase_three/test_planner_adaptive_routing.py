import pytest

from phase3.planner import decompose_query
from phase3.routing import select_requirement_route


@pytest.mark.parametrize(
    "query,expected_kind,expected_route",
    [
        ("Why do 3 retry policies behave differently during congestion?", "narrative", "dense"),
        (
            "How does Mistral 7B achieve faster inference and handle arbitrary sequence lengths?",
            "narrative",
            "dense",
        ),
        ("What is the remediation for ERR-9041?", "lookup", "bm25"),
        ("Why does ERR-9041 occur?", "lookup", "bm25"),
        ("What is the median in Table 1 for 2024?", "lookup", "bm25"),
        ("How many requests completed in 2024?", "lookup", "bm25"),
        ("How does Table 1 explain 2024 GDP?", "lookup", "bm25"),
        ('Why did "3 retries failed" appear?', "lookup", "bm25"),
    ],
)
def test_actual_planner_to_adaptive_router(query, expected_kind, expected_route):
    requirement = decompose_query(query).requirements[0]
    route = select_requirement_route(
        requirement,
        mode="adaptive",
        dense_available=True,
        has_pdfs=True,
        has_datasets=False,
    )
    assert (requirement.kind, route.effective_route) == (expected_kind, expected_route)
