from phase3.contracts import EvidencePassage,HydratedEvidence
from phase3.planner import decompose_query
from phase3.exact_evidence import CitationRef
from phase3.support import verify_claim


def _passage(text,block,line_start,line_end):
    return EvidencePassage(role="primary",text=text,citation=CitationRef(
      citation_id=block,document_id="doc",publication_id="p",source_version="sv",published_version="pv",
      artifact_sha256="sha",block_id=block,line_start=line_start,line_end=line_end,start=0,end=len(text),passage_sha256="hash"))


def _ev(req,*ps):
    return HydratedEvidence(requirement_id=req.id,document_id="doc",evidence_id="e",input_id="i",evidence_type="narrative",
                            pages=(),text="\n".join(p.text for p in ps),passages=ps,citations=tuple(p.citation for p in ps))


def test_anaphoric_policy_names_the_actual_field_instead_of_orphaned_sentence():
    req=decompose_query("Which configuration field must always be present?").requirements[0]
    text='The "Mode" field selects the operating mode. This field must always be present in the configuration.'
    claim=verify_claim(req,_ev(req,_passage(text,"p1",3,3)),"ws")
    assert claim is not None
    assert '"Mode" field' in claim.text and "must always be present" in claim.text
    orphan=verify_claim(req,_ev(req,_passage("This field must always be present in the configuration.","p2",5,5)),"ws")
    assert orphan is None


def test_explicit_section_polar_question_binds_prior_named_antecedent():
    req=decompose_query("Can the Mode field appear more than once?").requirements[0].model_copy(update={"section_hint":"1.1"})
    a=_passage('The "Mode" field selects the operating mode.',"p1",3,3)
    b=_passage("This field must not appear more than once.","p2",5,5)
    claim=verify_claim(req,_ev(req,a,b),"ws")
    assert claim is not None and len(claim.citations)==2
    assert '"Mode"' in claim.text and "must not appear more than once" in claim.text
    wrong=verify_claim(req,_ev(req,_passage('The "Region" field selects a region.',"x",3,3),b),"ws")
    assert wrong is None
    unbound=verify_claim(req,_ev(req,a,_passage(b.text,"far",20,20)),"ws")
    assert unbound is None
