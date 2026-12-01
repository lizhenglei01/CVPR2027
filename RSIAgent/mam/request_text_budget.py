"""Fit model-facing text to a transport envelope without changing the archive."""
from copy import deepcopy
import hashlib
import json

DEFAULT_MAX_TEXT_CHARS = 700000


def text_size(messages):
    values = []
    for message in messages:
        content = message.get('content', '')
        if isinstance(content, str):
            values.append(content)
        elif isinstance(content, list):
            values.extend(block['text'] for block in content
                          if isinstance(block, dict) and isinstance(block.get('text'), str))
    return len(json.dumps(values, ensure_ascii=False))


def evidence_quotes(value):
    """Keep source quotations attached to the selected diagnosis in excerpts."""
    found = []
    keys = {'quote', 'evidence', 'contrary_evidence', 'source_basis',
            'change_quote', 'requirement_quote'}

    def visit(item, selected=False):
        if isinstance(item, str):
            if selected and item and len(item) <= 16000:
                found.append(item)
        elif isinstance(item, list):
            for child in item:
                visit(child, selected)
        elif isinstance(item, dict):
            for key, child in item.items():
                visit(child, selected or key in keys)

    visit(value)
    return list(dict.fromkeys(found))


def _excerpt(value, limit, quotes):
    if len(value) <= limit:
        return value, None
    spans = [(0, limit * 3 // 4), (len(value) - limit // 4, len(value))]
    for quote in quotes:
        # Event blocks may encode stdout as a JSON string; preserve its exact
        # serialized spelling too, rather than missing a quotation in the middle.
        for spelling in {quote, json.dumps(quote, ensure_ascii=False)[1:-1]}:
            start = value.find(spelling)
            if start >= 0:
                spans.append((max(0, start - 120), min(len(value), start + len(spelling) + 120)))
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    parts, cursor = [], 0
    for start, end in merged:
        if start > cursor:
            parts.append(f'\n[... {start-cursor} characters omitted from model input; '
                         'the original request and source events remain archived ...]\n')
        parts.append(value[start:end])
        cursor = end
    return ''.join(parts), {'original_chars': len(value),
                          'original_sha256': hashlib.sha256(value.encode()).hexdigest(),
                          'included_source_spans': merged}


def fit_request_text(messages, *, quotes=(), max_chars=DEFAULT_MAX_TEXT_CHARS):
    """Limit oversized observation blocks, keeping images and system text intact.

    This is a request-size envelope, not a model-call or execution budget. It is
    applied only after a request is too large. Complete source events and the
    original request must be archived by the caller before sending the view.
    """
    original = deepcopy(messages)
    before = text_size(original)
    if before <= max_chars:
        return original, {'compacted': False, 'original_chars': before,
                          'model_chars': before, 'omissions': []}
    for limit in (48000, 16000, 8000, 4000, 2000, 1000, 500):
        view, omissions = deepcopy(original), []
        for mi, message in enumerate(view):
            if message.get('role') == 'system':
                continue
            content = message.get('content', '')
            if isinstance(content, str):
                message['content'], info = _excerpt(content, limit, quotes)
                if info:
                    omissions.append(dict(message=mi, **info))
            elif isinstance(content, list):
                for bi, block in enumerate(content):
                    if not isinstance(block, dict) or not isinstance(block.get('text'), str):
                        continue
                    block['text'], info = _excerpt(block['text'], limit, quotes)
                    if info:
                        omissions.append(dict(message=mi, block=bi, **info))
        after = text_size(view)
        if after <= max_chars:
            return view, {'compacted': True, 'original_chars': before,
                          'model_chars': after, 'omissions': omissions,
                          'source_completeness': 'excerpted; consult archived originals'}
    raise ValueError('Request cannot fit the transport envelope while preserving '
                     'system instructions and selected source quotations')
