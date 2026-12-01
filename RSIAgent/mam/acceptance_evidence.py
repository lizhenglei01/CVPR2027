"""Read supplied artifacts into source-addressable records for candidate extraction."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import posixpath
from zipfile import ZipFile
import xml.etree.ElementTree as ET

from mam.requirement_evidence import MAX_FILE_BYTES, MAX_XML_BYTES, read_public_artifact

NS = {'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
      'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
      'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
MAX_RECORD_CHARS = 180000


def _part(owner: str, target: str) -> str:
    result = (target.lstrip('/') if target.startswith('/') else
              posixpath.normpath(posixpath.join(posixpath.dirname(owner), target)))
    if result.startswith('../'):
        raise ValueError('Relationship escapes package')
    return result


def _pptx(path: Path) -> dict:
    before = sha256(path.read_bytes()).hexdigest()
    records, issues, used = [], [], 0
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) > 10000 or len(names) != len(set(names)):
            raise ValueError('Duplicate or excessive package members')

        def xml(name):
            nonlocal used
            info = archive.getinfo(name)
            used += info.file_size
            if info.file_size > MAX_XML_BYTES or used > 12 * MAX_XML_BYTES:
                raise ValueError('Package XML read limit exceeded')
            return ET.fromstring(archive.read(name))

        def relationships(owner):
            name = posixpath.join(posixpath.dirname(owner), '_rels',
                                 posixpath.basename(owner) + '.rels')
            if name not in names:
                return {}
            return {x.get('Id'): {'target': x.get('Target', ''),
                                  'mode': x.get('TargetMode', 'Internal'),
                                  'type': x.get('Type', '').rsplit('/', 1)[-1]}
                    for x in xml(name)}

        presentation = xml('ppt/presentation.xml')
        presentation_rels = relationships('ppt/presentation.xml')
        ordered = []
        for node in presentation.findall('p:sldIdLst/p:sldId', NS):
            rel = presentation_rels.get(node.get('{' + NS['r'] + '}id'))
            if rel is None or rel['mode'] == 'External':
                raise ValueError('Missing or external slide relationship')
            ordered.append(_part('ppt/presentation.xml', rel['target']))
        size = presentation.find('p:sldSz', NS)
        records.append({'location': 'presentation', 'value': {
            'slide_count': len(ordered), 'slide_size': dict(size.attrib) if size is not None else {}}})
        for page, name in enumerate(ordered, 1):
            root = xml(name)
            rels = relationships(name)
            objects = [n for n in root.iter() if n.tag in {
                '{' + NS['p'] + '}' + t for t in ('sp', 'pic', 'graphicFrame')}]
            records.append({'location': f'slide:{page}', 'value': {
                'part': name, 'object_count': len(objects), 'show': root.get('show', '1')}})
            for index, obj in enumerate(objects, 1):
                text = ''.join(n.text or '' for n in obj.iter('{' + NS['a'] + '}t'))
                styles = []
                for rp in obj.iter():
                    if rp.tag.rsplit('}', 1)[-1] not in {'rPr', 'defRPr', 'endParaRPr'}:
                        continue
                    style = dict(rp.attrib)
                    for child in rp.iter():
                        key = child.tag.rsplit('}', 1)[-1]
                        if key in {'latin', 'ea', 'cs'} and child.get('typeface'):
                            style[key] = child.get('typeface')
                        elif key in {'srgbClr', 'schemeClr'}:
                            style[key] = child.get('val')
                    if style and style not in styles:
                        styles.append(style)
                links = []
                for node in obj.iter():
                    if node.tag.rsplit('}', 1)[-1] not in {'hlinkClick', 'hlinkMouseOver'}:
                        continue
                    identity = node.get('{' + NS['r'] + '}id')
                    links.append({'element': node.tag.rsplit('}', 1)[-1],
                                  'attributes': dict(node.attrib),
                                  'relationship': rels.get(identity)})
                transforms = [dict(n.attrib) for n in obj.iter()
                              if n.tag.rsplit('}', 1)[-1] in {'off', 'ext'}]
                media = []
                for node in obj.iter('{' + NS['a'] + '}blip'):
                    identity = node.get('{' + NS['r'] + '}embed')
                    rel = rels.get(identity)
                    if rel:
                        member = _part(name, rel['target'])
                        available = member in names and archive.getinfo(member).file_size <= MAX_FILE_BYTES
                        media.append({'part': member, 'sha256': sha256(
                            archive.read(member)).hexdigest() if available else None})
                        if not available:
                            issues.append('Missing or oversized media: ' + member)
                records.append({'location': f'slide:{page}/object:{index}', 'value': {
                    'object_type': obj.tag.rsplit('}', 1)[-1],
                    'text': text[:1800], 'text_complete': len(text) <= 1800,
                    'direct_text_styles': styles[:16],
                    'styles_complete': len(styles) <= 16,
                    'paragraph_alignment': sorted({x.get('algn') for x in obj.iter(
                        '{' + NS['a'] + '}pPr') if x.get('algn')}),
                    'geometry': transforms, 'explicit_hyperlinks': links, 'media': media}})
                if len(text) > 1800 or len(styles) > 16:
                    issues.append('Object text/styles truncated: ' + records[-1]['location'])
    if sha256(path.read_bytes()).hexdigest() != before:
        raise RuntimeError('Artifact changed during structural read')
    elements, total = [], 0
    for record in records:
        value = json.dumps(record['value'], ensure_ascii=False, sort_keys=True,
                           separators=(',', ':'))
        line = '[' + record['location'] + '] ' + value
        if total + len(line) + 1 > MAX_RECORD_CHARS:
            issues.append('Artifact record budget exceeded')
            break
        elements.append({'location': record['location'], 'text': value})
        total += len(line) + 1
    return {'path': str(path), 'sha256': before, 'bytes': path.stat().st_size,
            'method': 'pptx_acceptance_structure_v1', 'elements': elements,
            'observed_text': '\n'.join('[' + e['location'] + '] ' + e['text'] for e in elements),
            'scope': 'presentation_order_all_slides_direct_object_properties',
            'read_complete': not issues, 'read_issues': issues,
            'limitations': ['Not a rendered visual inspection.',
                           'Inherited master/theme styles and interactions are not executed.',
                           'Explicit relationship records do not prove destination validity.']}


def read_acceptance_artifact(path: str | Path) -> dict:
    path = Path(path).resolve(strict=True)
    if not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError('Artifact missing or exceeds bounded read limit')
    if path.suffix.lower() == '.pptx':
        return _pptx(path)
    reading = read_public_artifact(path)
    reading['limitations'] = ['Only properties exposed by ' + reading['method'] +
                              ' in scope ' + reading['scope'] + ' were read.']
    return reading
