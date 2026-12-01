"""Bounded read-only extraction from a supplied public deliverable file."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, BadZipFile
import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET


MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_XML_BYTES = 3 * 1024 * 1024
MAX_TEXT_CHARS = 90000


def _zip_text(path: Path) -> tuple[list[dict], bool, str]:
    elements, total = [], 0
    complete = True
    with ZipFile(path) as archive:
        names = archive.namelist()
        if path.suffix.lower() == '.pptx':
            names = sorted((name for name in names if re.fullmatch(
                r'ppt/slides/slide\d+\.xml', name)),
                key=lambda name: int(re.search(r'slide(\d+)', name).group(1)))
        elif path.suffix.lower() == '.docx':
            names = [name for name in names if name == 'word/document.xml']
        elif path.suffix.lower() == '.xlsx':
            names = [name for name in names if name == 'xl/sharedStrings.xml'
                     or re.fullmatch(r'xl/worksheets/sheet\d+\.xml', name)]
        else:
            names = [name for name in names if name.endswith('.xml')][:40]
        for name in names:
            info = archive.getinfo(name)
            if info.file_size > MAX_XML_BYTES or total + info.file_size > MAX_XML_BYTES:
                complete = False
                continue
            raw = archive.read(name)
            total += len(raw)
            try:
                root = ET.fromstring(raw)
            except ET.ParseError:
                complete = False
                continue
            if path.suffix.lower() == '.pptx':
                shapes = [node for node in root.iter() if node.tag.rsplit('}', 1)[-1]
                          in {'sp', 'graphicFrame'}]
            elif path.suffix.lower() == '.docx':
                shapes = [node for node in root.iter() if node.tag.rsplit('}', 1)[-1] == 'p']
            else:
                shapes = [root]
            for index, shape in enumerate(shapes):
                chunks = [node.text or '' for node in shape.iter()
                          if node.tag.rsplit('}', 1)[-1] in {'t', 'v'}]
                value = ''.join(chunks).strip()
                if value:
                    elements.append({'location': f'{name}#object{index + 1}', 'text': value})
                if len(elements) >= 600:
                    complete = False
                    break
            if not complete and len(elements) >= 600:
                break
    return elements, complete, ','.join(names)


def read_public_artifact(path: str | Path) -> dict:
    """Read a caller-supplied file. It never discovers private or grader paths."""
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError('Artifact is missing, not a file, or exceeds the read limit')
    before = (path.stat().st_size, path.stat().st_mtime_ns)
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    suffix = path.suffix.lower()
    complete, elements = True, []
    if suffix in {'.pptx', '.docx', '.xlsx', '.ubz', '.odp', '.odt'}:
        try:
            elements, complete, member_scope = _zip_text(path)
        except BadZipFile:
            elements, complete, member_scope = [], False, 'unreadable_zip'
        scope = 'archive_members:' + member_scope
    elif suffix == '.pdf':
        if shutil.which('pdftotext'):
            process = subprocess.run(['pdftotext', '-layout', str(path), '-'],
                                     capture_output=True, text=True, timeout=20,
                                     check=False)
            complete = process.returncode == 0
            elements = [{'location': 'pdf_extracted_text', 'text': process.stdout}]
        else:
            complete = False
        scope = 'pdf_text_layer_only'
    elif suffix in {'.txt', '.md', '.tex', '.bib', '.csv', '.json', '.xml', '.html'}:
        elements = [{'location': 'entire_file', 'text': payload.decode('utf-8', 'replace')}]
        scope = 'entire_text_file'
    else:
        complete, scope = False, 'metadata_only_unsupported_format'
    observed = '\n'.join(f"[{item['location']}] {item['text']}" for item in elements)
    if len(observed) > MAX_TEXT_CHARS:
        observed = observed[:MAX_TEXT_CHARS]
        complete = False
    after = (path.stat().st_size, path.stat().st_mtime_ns)
    if before != after or sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError('Artifact changed while being read')
    return {'path': str(path), 'sha256': digest, 'bytes': len(payload),
            'scope': scope, 'read_complete': complete,
            'observed_text': observed, 'elements': elements[:600],
            'method': 'bounded_local_file_read_v1'}
