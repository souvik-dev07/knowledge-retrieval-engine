"""Independent schema-only tests for bounded natural aggregate compilation."""
from types import SimpleNamespace as N
import pytest

from phase3.contracts import Requirement
from phase3.dataset_natural_binding import bind_natural_dataset
from phase3.structured_binding_sources import _BindingError
from phase2.knowledge_map.contracts import ColumnRef,SheetRef


def cols(extra=()):
    return tuple(ColumnRef(id=f"c{i}",name=name,source_column=i,types=types)
                 for i,(name,types) in enumerate((
                     ("pressure_kpa",("decimal",)),("location",("string",)),("year",("integer",)),
                     ("failed",("boolean",)),("volume",("decimal",)),("category",("string",)),*extra),1))


def scope(*,name="instrument archive",document_id="meters",columns=None,sheet_id="s1",sheet_name="Survey",coverage="complete"):
    columns=cols() if columns is None else columns
    p=N(document_id=document_id,kind="dataset",dataset_artifact_id="art-"+document_id)
    d=N(filename=name+".csv",dataset=N(artifact_id=p.dataset_artifact_id,capabilities=N(record_streaming=True,exact_calculations=True)),sheets=(
        SheetRef(id=sheet_id,name=sheet_name,source_sheet=1,row_count=8,coverage=coverage,columns=columns),))
    return (p,d)


def req(q,hints=()):
    return Requirement(id="q",text=q,offset_start=0,offset_end=len(q),kind="narrative",terms=("instrument",),document_hints=hints)


@pytest.mark.parametrize("q,op,col,filters,groups",[
    ("What is the average pressure kpa?","avg","c1",(),()),
    ("Compute mean pressure_kpa","avg","c1",(),()),
    ("Find maximum volume","max","c5",(),()),
    ("What is the minimum pressure kpa?","min","c1",(),()),
    ("What was the total volume for year 2024?","sum","c5",(("c3","eq","2024"),),()),
    ("What is the mean volume in 2024?","avg","c5",(("c3","eq","2024"),),()),
    ("Show average volume for location 'North Valley'","avg","c5",(("c2","eq","North Valley"),),()),
    ("Calculate total volume where category equals New Models","sum","c5",(("c6","eq","New Models"),),()),
    ("What is the average volume with failed is false?","avg","c5",(("c4","eq",False),),()),
    ("What is the highest pressure kpa where year at least 2020?","max","c1",(("c3","gte","2020"),),()),
    ("How many records are there in 2024?","count",None,(("c3","eq","2024"),),()),
    ("How many rows where failed is true?","count",None,(("c4","eq",True),),()),
    ("Count records from instrument archive where location is North Valley","count",None,(("c2","eq","North Valley"),),()),
    ("According to 'instrument archive', what is the total volume?","sum","c5",(),()),
    ("What is total volume according to 'instrument archive'?","sum","c5",(),()),
    ("In instrument archive, how many records?","count",None,(),()),
    ("What is the average volume from instrument archive.csv?","avg","c5",(),()),
    ("What is total volume by category?","group_by","c5",(),("c6",)),
    ("Count rows by category and year","group_by",None,(),("c6","c3")),
    ("Count non-null pressure kpa values","count","c1",(),()),
    ("How many pressure kpa values are non-null?","count","c1",(),()),
    ("What is the total volume where year >= 2020 and location is North Valley?","sum","c5",(("c3","gte","2020"),("c2","eq","North Valley")),()),
    ("What is the average of volumes?","avg","c5",(),()),
    ("What is the total of volumes from instrument archive?","sum","c5",(),()),
])
def test_schema_only_exact_plans(q,op,col,filters,groups):
    out=bind_natural_dataset(req(q),(scope(),),hard_scoped=False)
    assert out and out.operation==op and out.target_column==col, (q,out)
    assert tuple((p.column,p.op,p.value) for p in out.predicates)==filters
    assert out.group_by_columns==groups


def test_date_and_scope_ambiguous_filters():
    date_col=cols((("date",("date",)),))
    p=scope(columns=date_col)
    out=bind_natural_dataset(req("What is the sum of volume where date after 2025-03-01?"),(p,),hard_scoped=False)
    assert out.predicates[0].op=="gt" and out.predicates[0].value=="2025-03-01"
    out=bind_natural_dataset(req("What is the sum of volume on 2025-03-01?"),(p,),hard_scoped=False)
    assert out.predicates[0].column=="c7"
    with pytest.raises(_BindingError,match="ambiguous_temporal"):
        bind_natural_dataset(req("What is the sum of volume in 2025?"),(p,),hard_scoped=False)


@pytest.mark.parametrize("q,reason",[
    ("What is average volume for North Valley?","unbound_structured_filter_column"),
    ("What is total volume where missing column is North Valley?","unbound_structured_filter_column"),
    ("What is total volume where location is North Valley or East?","ambiguous_predicate_value"),
    ("What is average volume where year is probably 2024?","invalid_predicate_type"),
    ("What is average volume by category?","unsupported_group_operation"),
    ("What is total volume in missing.csv?","structured_source_unavailable"),
    ("What is total volume from unknown registry?","unbound_structured_selector_qualifier"),
    ("What is total volume where location above North?","invalid_predicate_type"),
    ("What is mean volume where failed is possibly true?","invalid_predicate_type"),
    ("What is mean volume approximately?","unbound_structured_selector_qualifier"),
])
def test_partial_meaning_never_returns_unfiltered_plan(q,reason):
    with pytest.raises(_BindingError,match=reason):
        bind_natural_dataset(req(q),(scope(),),hard_scoped=False)


def test_no_schema_anchor_leaves_narrative_untouched():
    assert bind_natural_dataset(req("What is the average rainfall on the coast?"),(scope(),),hard_scoped=False) is None
    assert bind_natural_dataset(req("How many objects orbit Earth?"),(scope(),),hard_scoped=False) is None
    assert bind_natural_dataset(req("What is the purpose of maximum safety?"),(scope(),),hard_scoped=False) is None


def test_same_schema_multiple_sources_requires_unique_authorized_scope():
    one=scope();two=scope(name="warehouse registers",document_id="stores")
    with pytest.raises(_BindingError,match="ambiguous_structured_dataset_or_column"):
        bind_natural_dataset(req("What is the average volume?"),(one,two),hard_scoped=False)
    plan=bind_natural_dataset(req("What is the average volume from warehouse registers?"),(one,two),hard_scoped=False)
    assert plan.document_id=="stores"
    plan=bind_natural_dataset(req("What is average volume?",hints=("warehouse registers",)),(one,two),hard_scoped=True)
    assert plan.document_id=="stores"
    with pytest.raises(_BindingError,match="ambiguous_column"):
        bind_natural_dataset(req("What is mean volume?"),(scope(columns=cols((("volumes",("decimal",)),))),),hard_scoped=True)


def test_confirmed_name_bound_calculation_requires_exact_capability():
    p,d=scope()
    d.dataset.capabilities.exact_calculations=False
    with pytest.raises(_BindingError,match="exact_calculations_unavailable"):
        bind_natural_dataset(req("What is average volume?"),((p,d),),hard_scoped=True)
    with pytest.raises(_BindingError,match="exact_calculations_unavailable"):
        bind_natural_dataset(req("Count rows for category North"),((p,d),),hard_scoped=True)
    count=bind_natural_dataset(req("How many records?"),((p,d),),hard_scoped=True)
    assert count.operation=="count" and not count.predicates
    d.dataset.capabilities.record_streaming=False
    with pytest.raises(_BindingError,match="dataset_incomplete_or_streaming_disabled"):
        bind_natural_dataset(req("How many records?"),((p,d),),hard_scoped=True)

def test_named_sheet_and_unbound_narrative_source():
    p,d=scope()
    d.sheets=(*d.sheets,SheetRef(id="s2",name="Review",source_sheet=2,row_count=4,
                                coverage="complete",columns=cols()))
    with pytest.raises(_BindingError,match="ambiguous_structured_dataset_or_column"):
        bind_natural_dataset(req("What is avg volume in instrument archive?"),((p,d),),hard_scoped=True)
    plan=bind_natural_dataset(req("What is avg volume in instrument archive sheet Review?"),((p,d),),hard_scoped=True)
    assert plan.sheet_id=="s2"
    assert bind_natural_dataset(req("What purpose does a total dataset serve in a technical dataset?"),((p,d),),hard_scoped=False) is None


def test_bare_year_is_not_consumed_as_numeric_dataset_name():
    numerical=scope(name="2024",document_id="history")
    plan=bind_natural_dataset(req("What is the average volume in 2024?"),(numerical,),hard_scoped=True)
    assert plan.predicates[0].column=="c3" and plan.predicates[0].value=="2024"
    explicit=bind_natural_dataset(req('What is average volume in "2024"?'),(numerical,),hard_scoped=True)
    assert not explicit.predicates

def test_unknown_explicit_source_never_widens_schema_bound_query():
    for q in ("According to unknown registry, what is average volume?",
              "What is average volume according to unknown registry?"):
        with pytest.raises(_BindingError,match="structured_source_unavailable"):
            bind_natural_dataset(req(q),(scope(),),hard_scoped=False)
    assert bind_natural_dataset(req("According to unknown registry, what is average rainfall?"),(scope(),),hard_scoped=False) is None
    with pytest.raises(_BindingError,match="ambiguous_structured_source"):
        bind_natural_dataset(req("What is average volume?",hints=("a","b")),(scope(),),hard_scoped=False)


@pytest.mark.parametrize("q,expected",[
    ("What is total volume where location is North Valley from instrument archive?", "sum"),
    ("What is average volume from instrument archive in 2024?", "avg"),
    ("Count records that have category West", "count"),
    ("Count rows whose category is Blue", "count"),
    ("For each category, what is total volume?", "group_by"),
    ("Count records for each category", "group_by"),
    ("Count by category", "group_by"),
    ("What is total number of records?", "count"),
    ("Average volume of records where category is New", "avg"),
    ("Average volume for records with category New", "avg"),
])
def test_general_clause_order_and_labelled_relationships(q,expected):
    assert bind_natural_dataset(req(q),(scope(),),hard_scoped=False).operation==expected


def test_schema_compatibility_counts_blocked_alternative_not_executability():
    first=scope()
    text_columns=tuple(c.model_copy(update={"types":("string",)}) if c.name=="volume" else c for c in cols())
    incompatible=scope(document_id="other",name="other registry",columns=text_columns)
    with pytest.raises(_BindingError,match="ambiguous_structured_dataset_or_column"):
        bind_natural_dataset(req("Total volume for category North"),(first,incompatible),hard_scoped=False)
    second=scope(document_id="other",name="other registry")
    second[1].dataset.capabilities.exact_calculations=False
    with pytest.raises(_BindingError,match="ambiguous_structured_dataset_or_column"):
        bind_natural_dataset(req("Total volume for category North"),(first,second),hard_scoped=False)
    nullable_cols=tuple(c.model_copy(update={"types":("decimal","string")}) if c.name=="volume" else c for c in cols())
    out=bind_natural_dataset(req("What is average volume?"),(scope(columns=nullable_cols),),hard_scoped=True)
    assert out.target_column=="c5"


@pytest.mark.parametrize("q",[
    "How many rows in instrument archive are there where location is North Valley?",
    "How many rows are there in instrument archive where location is North Valley?",
    "How many rows with location North Valley are there in instrument archive?",
    "How many rows with location North Valley in instrument archive are there?",
])
def test_existential_count_around_source_and_filters(q):
    plan=bind_natural_dataset(req(q),(scope(),),hard_scoped=False)
    assert plan.operation=="count" and plan.predicates[0].value=="North Valley"


def test_malformed_source_cannot_make_competing_dataset_unique():
    one=scope();two=scope(name="other records",document_id="other")
    two[1].dataset.artifact_id="mismatched"
    with pytest.raises(_BindingError,match="ambiguous_structured_dataset_or_column"):
        bind_natural_dataset(req("Sum volume for category West"),(one,two),hard_scoped=False)
    with pytest.raises(_BindingError,match="structured_source_unavailable"):
        bind_natural_dataset(req("Sum volume from other records"),(one,two),hard_scoped=False)
    del one[1].dataset.capabilities
    with pytest.raises(_BindingError,match="structured_source_unavailable"):
        bind_natural_dataset(req("Sum volume"),(one,),hard_scoped=True)
