"""Literal-only recovery for tagged JSON and unique native JSON records."""
from copy import deepcopy
import json
import re

from mam.contextual_evidence_graph import _json_field_span
from mam.filled_field_batch import _batch_refs
from mam.citation_location import json_path_pointer


def bind_expert_ref(ref,bundle):
    try:
        return _batch_refs([ref],bundle)[0],None
    except (ValueError,KeyError,TypeError):
        pass
    sid=ref.get('source_id');source=bundle['sources'].get(sid,{})
    text=source.get('observed_text','');quote=ref.get('quote');location=ref.get('location','')
    if not isinstance(quote,str) or not quote or not isinstance(location,str):
        raise ValueError('Missing exact quote or location')
    candidates=[]
    # A model may address a labeled JSON value printed by a tool, not a whole
    # JSON document. Select the actual label before resolving the field path.
    label=re.match(r'^([A-Za-z_][A-Za-z_0-9]*)(?=\[|\.|$)',location)
    if label:
        matches=list(re.finditer(r'(?m)^'+re.escape(label[1])+r'[ \t]+',text))
        if len(matches)==1:
            start=matches[0].end()
            while start<len(text) and text[start].isspace():start+=1
            try:
                _,end=json.JSONDecoder().raw_decode(text,start)
                suffix=location[len(label[1]):]
                pointer=json_path_pointer('root'+suffix)
                if pointer.startswith('/root'):pointer=pointer[len('/root'):]
                lo,hi=(_json_field_span(text[start:end],pointer) if pointer else (0,end-start))
                candidates.append((start+lo,start+hi,'tagged_json_field'))
            except (ValueError,TypeError):pass
    # A native workbook inventory may use a different top-level container name
    # from a model hint. Only an exact and globally unique addressed JSON record
    # is accepted; an XML copy or another sheet is never chosen arbitrarily.
    selector=re.search(r'\[([A-Za-z_][A-Za-z_0-9]*)=([^\]]+)\]',location)
    if selector:
        try:document=json.loads(text)
        except (ValueError,TypeError):document=None
        key,wanted=selector.groups();wanted=wanted.strip('"\'')
        found=[]
        def walk(value,path):
            if isinstance(value,dict):
                if str(value.get(key,''))==wanted:found.append(path)
                for k,v in value.items():walk(v,path+[str(k)])
            elif isinstance(value,list):
                for n,v in enumerate(value):walk(v,path+[str(n)])
        walk(document,[])
        if len(found)==1:
            pointer='/'+'/'.join(p.replace('~','~0').replace('/','~1') for p in found[0])
            try:
                lo,hi=_json_field_span(text,pointer)
                candidates.append((lo,hi,'unique_addressed_json_record'))
            except (ValueError,TypeError):pass
    bound=[]
    for lo,hi,method in candidates:
        field=text[lo:hi]
        if field.count(quote)!=1:continue
        start=lo+field.index(quote)
        normalized=dict(source_id=sid,quote=quote,start=start,end=start+len(quote))
        result=_batch_refs([normalized],bundle)[0]
        if result not in [r for r,_ in bound]:bound.append((result,method))
    if len(bound)!=1:raise ValueError('No unique literal record binding; no first-hit fallback')
    result,method=bound[0]
    return result,dict(original_ref=deepcopy(ref),bound_ref=result,method=method,
                       quote_changed=False,semantic_relation_verified=False)
