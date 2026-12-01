"""Literal citation localization only; never certify the claim being cited."""
import re


def json_path_pointer(location):
    """Normalize a bounded field/index JSONPath subset, without eval or guessing."""
    if not isinstance(location, str) or location.startswith('/'):
        return location
    path = location[2:] if location.startswith('$.') else location
    tokens = re.findall(r'[A-Za-z_][A-Za-z_0-9]*|\[[0-9]+\]|\.', path)
    if ''.join(tokens) != path or not tokens:
        return location
    parts = []
    expect_field = True
    for token in tokens:
        if token == '.':
            if expect_field: return location
            expect_field = True
        elif token.startswith('['):
            if expect_field: return location
            parts.append(token[1:-1])
        else:
            if not expect_field: return location
            parts.append(token); expect_field = False
    if expect_field or len(parts) < 2: return location
    return '/' + '/'.join(parts)


def quote_candidates(text, quote, radius=180):
    if not isinstance(quote, str) or not quote: raise ValueError('Missing literal quote')
    rows = []; start = 0
    while True:
        pos = text.find(quote, start)
        if pos < 0: break
        lo, hi = max(0, pos-radius), min(len(text), pos+len(quote)+radius)
        rows.append({'start': pos, 'end': pos+len(quote),
                     'context_start': lo, 'context': text[lo:hi]})
        start = pos + 1
    return rows


def anchor_context(ref, text):
    """Require an exact unique context; never take the first repeated occurrence."""
    context = ref.get('exact_context')
    quote = ref.get('quote')
    if (not isinstance(context, str) or not context or not isinstance(quote, str)
            or not quote or context.count(quote) != 1 or text.count(context) != 1):
        raise ValueError('Citation context must uniquely contain the exact quote')
    start = text.index(context) + context.index(quote)
    return {'source_id': ref['source_id'], 'start': start, 'end': start+len(quote),
            'quote': quote, 'binding_method': 'unique_exact_context',
            'validated_context': context}
