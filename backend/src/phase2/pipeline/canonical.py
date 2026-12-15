"""Canonical input bytes bound to a committed PDF publication."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from phase2.pipeline.contracts import CorruptedArtifactError


@dataclass(frozen=True, slots=True)
class CanonicalPublication:
    chunked: bytes
    manifest: bytes

    @property
    def digest(self) -> str:
        material = sha256(self.chunked).digest() + sha256(self.manifest).digest()
        return sha256(material).hexdigest()

    @classmethod
    def capture(cls, directory: Path, identity: tuple[str, str, str]) -> "CanonicalPublication":
        result = cls((directory / "chunked.json").read_bytes(), (directory / "embedding_inputs.json").read_bytes())
        if not result.matches(identity):
            raise CorruptedArtifactError("Canonical publication identity or digest does not match")
        return result

    def matches(self, identity: tuple[str, str, str]) -> bool:
        canonical = json.loads(self.chunked)
        manifest = json.loads(self.manifest)
        document = manifest.get("document", {})
        keys = ("document_id", "source_version", "published_version")
        return (
            tuple(canonical.get(k) for k in keys) == identity
            and tuple(document.get(k) for k in keys) == identity
            and manifest.get("canonical_artifact", {}).get("sha256") == sha256(self.chunked).hexdigest()
        )
