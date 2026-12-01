"""Exact record/JSON-field citation binding; no fuzzy text edits or semantics."""
from copy import deepcopy
from mam.filled_field_batch import _batch_refs
from mam.contextual_evidence_graph import _json_field_span


def bind_record_field_ref(ref,bundle):
    source=bundle['sources'].get(ref.get('source_id'),{})
    location=ref.get('location','');quote=ref.get('quote')
    if any(e['location']==location for e in source.get('elements',[])):
        return _batch_refs([ref],bundle),None
    owners=[e for e in source.get('elements',[])
            if isinstance(location,str) and location.startswith(e['location']+'/')]
    if not owners:return _batch_refs([ref],bundle),None
    owner=max(owners,key=lambda e:len(e['location']))
    lo,hi=_json_field_span(owner['text'],location[len(owner['location']):])
    field=owner['text'][lo:hi]
    if not isinstance(quote,str) or not quote or field.count(quote)!=1:
        raise ValueError('Quote absent or ambiguous inside the specified JSON field')
    marker='['+owner['location']+'] '+owner['text'];text=source['observed_text']
    if text.count(marker)!=1:raise ValueError('Original owner record is not unique')
    start=text.index(marker)+len(owner['location'])+3+lo+field.index(quote)
    normalized={'source_id':ref['source_id'],'quote':quote,'start':start,'end':start+len(quote)}
    bound=_batch_refs([normalized],bundle)
    return bound,{'original_ref':deepcopy(ref),'bound_ref':bound[0],
        'method':'literal_quote_in_actual_record_json_field','quote_changed':False}
