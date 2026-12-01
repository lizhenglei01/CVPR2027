"""Read existing knowledge for startup reuse; never generate or rewrite it."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path


@dataclass(frozen=True)
class LibraryMemory:
    path: str
    name: str
    description: str
    applicability: str
    text: str
    sha256: str
    provenance: dict

    def for_review(self):
        return asdict(self)


def index_memories(roots):
    """Only explicitly configured libraries are searched, not historical run trees."""
    entries = []
    seen = set()
    for value in roots:
        root = Path(value).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ValueError('Memory library root must be a directory')
        for path in sorted(root.rglob('MEMORY.txt')):
            if path.is_symlink() or root not in path.resolve().parents:
                continue
            text = path.read_text(encoding='utf-8')
            if not text.strip():
                continue
            digest = hashlib.sha256(text.encode()).hexdigest()
            if digest in seen:
                continue
            meta_path = path.with_name('metadata.json')
            metadata = {}
            if meta_path.exists():
                if meta_path.is_symlink():
                    raise ValueError('Memory metadata must be a regular library file')
                metadata = json.loads(meta_path.read_text(encoding='utf-8'))
                if not isinstance(metadata, dict):
                    raise ValueError('Memory metadata must be a JSON object')
            for key in ('name', 'description', 'applicability'):
                if key in metadata and not isinstance(metadata[key], str):
                    raise ValueError('Memory metadata ' + key + ' must be text')
            entries.append(LibraryMemory(str(path.resolve()), metadata.get('name') or path.parent.name,
                metadata.get('description', ''), metadata.get('applicability', ''),
                text, digest, metadata))
            seen.add(digest)
    return entries
