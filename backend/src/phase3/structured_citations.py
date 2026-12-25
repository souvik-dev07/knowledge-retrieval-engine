"""Bridge verified displayed PDF selections to canonical source row citations."""
from time import monotonic

from phase2.contracts import CanonicalArtifact
from phase2.pipeline.contracts import CorruptedArtifactError
from .hydration import _mint_citation, reconstruct_verified_table_rows
from .structured_contracts import StructuredPlan
from .structured_grid import load_verified_pdf_grid


def selected_pdf_citations(commits, pointers, results, deadline):
    """Recheck each displayed cell against the pinned source before minting citations.

    Typed lineage remains the calculation authority. Generic citations expose
    the actual physical source row, not a model-generated location.
    """
    by_doc={p.document_id:p for p in pointers}
    output={}
    for result in results:
        if (result.source_kind!="pdf_table" or result.operation!="select"
                or result.status!="supported" or not result.complete or not result.rows):
            continue
        pointer=by_doc.get(result.document_id)
        plan=result.execution_plan
        if (pointer is None or not isinstance(plan,StructuredPlan)
                or not plan.block_id or len(result.rows)!=len(result.row_citations)):
            raise CorruptedArtifactError("Structured PDF citation has missing verified source")
        retained=commits.canonical_publication(pointer)
        if retained is None:
            raise CorruptedArtifactError("Structured PDF citation source unavailable")
        grid,reason=load_verified_pdf_grid(pointer,retained,block_id=plan.block_id,
            continuation_block_ids=plan.continuation_block_ids,max_rows=plan.max_scanned_rows,deadline=deadline)
        if grid is None or reason:
            raise CorruptedArtifactError("Structured PDF citation grid unavailable")
        rows={(r.block_id,r.row_number,r.page_number):r for r in grid.rows}
        artifact=CanonicalArtifact.model_validate_json(retained.chunked)
        cache={}
        refs=[]
        for value,loc in zip(result.rows,result.row_citations,strict=True):
            if monotonic()>=deadline:
                raise CorruptedArtifactError("Structured PDF citation deadline exceeded")
            if (loc.document_id,loc.source_version,loc.published_version,loc.artifact_id)!=(
                pointer.document_id,pointer.source_version,pointer.published_version,pointer.canonical_digest):
                raise CorruptedArtifactError("Structured PDF citation identity mismatch")
            row=rows.get((loc.block_id,loc.row_number,loc.page))
            if row is None or not loc.cell_coordinates or len(loc.cell_coordinates)!=len(result.selected_columns):
                raise CorruptedArtifactError("Structured PDF row identity mismatch")
            expected={}
            for coord,name in zip(loc.cell_coordinates,result.selected_columns,strict=True):
                if coord not in row.cell_coordinates:
                    raise CorruptedArtifactError("Structured PDF source cell mismatch")
                index=row.cell_coordinates.index(coord)
                if grid.headers[index]!=name or name in expected:
                    raise CorruptedArtifactError("Structured PDF source header mismatch")
                cell=row.cells[index]
                expected[name]=None if cell.is_null else cell.raw
            if expected!=value:
                raise CorruptedArtifactError("Displayed structured PDF value differs from source")
            if loc.block_id not in cache:
                block=artifact.blocks[loc.block_id].model_dump(mode="python")
                cap=artifact.blocks.get(str(block.get("caption_id")))
                caption=cap.content if cap is not None and cap.status=="evidence" else None
                cache[loc.block_id]={(n,p):(coords,text) for n,p,coords,text in
                    reconstruct_verified_table_rows(block,artifact.filename,caption)}
            source_row=cache[loc.block_id].get((loc.row_number,loc.page))
            if source_row is None or source_row[0]!=row.cell_coordinates:
                raise CorruptedArtifactError("Structured PDF canonical row serialization mismatch")
            coords,text=source_row
            refs.append(_mint_citation(pointer,retained.digest,loc.page,loc.block_id,None,None,text,
                                 row_index=loc.row_number,cell_coordinates=coords))
        output[result.requirement_id]=tuple(refs)
    return output
