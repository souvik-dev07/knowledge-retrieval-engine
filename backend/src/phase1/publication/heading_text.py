"""Trusted navigation labels without replacing physical heading evidence."""
from hashlib import sha256


def heading_navigation_text(block):
    """Use a whitespace-only derived label backed by this canonical source.

    Navigation and embedding context may use the equivalent logical label.
    Cited passage text and physical source offsets always use block.content.
    Legacy or inconsistent metadata cannot substitute a new heading.
    """
    content=block.get("content")
    label=block.get("logical_heading")
    proof=block.get("native_text_source_proof")
    if (block.get("type")=="heading" and block.get("native_text_source_proof_status")=="verified"
            and isinstance(content,str) and isinstance(label,str) and label.strip()
            and isinstance(proof,dict) and proof.get("text_sha256")==sha256(content.encode("utf-8")).hexdigest()
            and "".join(label.split())=="".join(content.split())):
        return label
    return content
