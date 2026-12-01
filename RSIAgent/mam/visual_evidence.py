"""Bind a proposed image reading to supplied bytes, without certifying its text."""
from copy import deepcopy
import hashlib
from pathlib import Path


IMAGE_EVIDENCE_CONTRACT = (
    '\n\nIndependent edits need separate candidate IDs, targets, evidence and trials; '
    'do not bundle unrelated text and image edits. For image-only observations use '
    'image_evidence:[{image_path,location,quote}] referencing an attached image, '
    'not primary evidence, contrary_evidence or priority source_quotes. Keep text '
    'quotes in those primary fields; evidence may be empty for an image-only '
    'candidate awaiting readback. The host binds image bytes, not the truth of '
    'the transcription; these candidates remain pending source readback and '
    'cannot authorize execution. For image-only comparison records use '
    'decision=needs_observation and observed_quote=null, explaining the image '
    'location. Do not invent missing readings or combine edits to supply evidence.')


def freeze_image_sources(packet):
    """Record attached-file hashes on the host before inference, never OCR text."""
    visual = next((e for e in reversed(packet.get('events', []))
                   if isinstance(e, dict) and e.get('image_paths')), None)
    sources = []
    for path in visual['image_paths'] if visual else []:
        if not isinstance(path, str):
            continue
        try:
            content = Path(path).read_bytes()
        except OSError:
            continue
        if content:
            sources.append({'image_path': path,
                            'sha256': hashlib.sha256(content).hexdigest()})
    packet['image_source_manifest'] = sources


def bind_image_evidence(entries, packet):
    """Only the latest attached visual event is visible to ModelAdapter.json."""
    if not isinstance(entries, list) or not entries:
        return [], ['invalid_image_evidence']
    visual = next(((i, event) for i, event in reversed(list(enumerate(
        packet.get('events', [])))) if isinstance(event, dict) and event.get('image_paths')), None)
    allowed = visual[1]['image_paths'] if visual else []
    frozen = {r['image_path']: r['sha256'] for r in packet.get('image_source_manifest', [])
              if isinstance(r, dict) and isinstance(r.get('image_path'), str)
              and isinstance(r.get('sha256'), str)}
    bound, errors = [], []
    for entry in entries:
        if not isinstance(entry, dict) or any(
                not isinstance(entry.get(k), str) or not entry[k].strip()
                for k in ('image_path', 'location', 'quote')):
            errors.append('invalid_image_evidence')
            continue
        path = entry['image_path']
        if path not in allowed:
            errors.append('image_not_attached')
            continue
        try:
            content = Path(path).read_bytes()
        except OSError:
            errors.append('image_source_unavailable')
            continue
        if not content:
            errors.append('image_source_empty')
            continue
        checksum = hashlib.sha256(content).hexdigest()
        if checksum != frozen.get(path):
            errors.append('image_source_not_frozen_or_changed')
            continue
        bound.append({**deepcopy(entry), 'event_index': visual[0],
                      'iters': visual[1].get('iters'),
                      'sha256': checksum,
                      'source_link_verified': True, 'transcription_verified': False,
                      'primary_fact': False})
    return bound, sorted(set(errors))
