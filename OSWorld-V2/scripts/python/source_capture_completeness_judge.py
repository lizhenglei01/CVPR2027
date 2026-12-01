#!/usr/bin/env python3
"""Judge whether an ordered source-document screenshot set is complete."""
from __future__ import annotations

import argparse, base64, json, os, re, time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

def ask(url, model, key, prompt, image):
    content=[{"type":"text","text":prompt}]
    if image.is_file(): content.append({"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(image.read_bytes()).decode()}})
    body={"model":model,"messages":[{"role":"user","content":content}],"temperature":0,"max_tokens":128,"thinking":{"type":"disabled"}}
    req=Request(url.rstrip('/')+'/chat/completions',data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    for attempt in range(3):
        try:
            with urlopen(req,timeout=45) as response: return json.load(response)
        except HTTPError:
            if attempt == 2: raise
            time.sleep(2 ** attempt)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--capture-dir',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--model',default='deepseek-v4-flash-vision-exp'); ap.add_argument('--base-url',default='https://api.deepseek.com'); ap.add_argument('--stride',type=int,default=4); ap.add_argument('--source-name',default='',help='Expected source document name from the task instruction') ; args=ap.parse_args()
    key=os.environ.get('DEEPSEEK_API_KEY');
    if not key: raise SystemExit('DEEPSEEK_API_KEY is required')
    events=[]; log=args.capture_dir/'source_capture.jsonl'
    if log.is_file():
        for line in log.read_text(errors='replace').splitlines():
            try: events.append(json.loads(line))
            except json.JSONDecodeError: pass
    # The capture plugin omits the path on duplicate events to avoid storing
    # the same PNG twice. Resolve those events back to the last real image by
    # content hash, so a sampled duplicate still carries visual context.
    hash_to_image={}
    for item in events:
        if item.get('hash') and item.get('screenshot'):
            hash_to_image[item['hash']]=Path(item['screenshot'])

    results=[]
    seen_hashes=[]
    cumulative=[]
    for event in events[::max(1,args.stride)]:
        image=Path(event.get('screenshot') or hash_to_image.get(event.get('hash'), ''))
        if event.get('hash') and event['hash'] not in seen_hashes:
            seen_hashes.append(event['hash'])
        cumulative.append({
            'sequence': event.get('sequence'),
            'action': event.get('action'),
            'step': event.get('step'),
            'duplicate': event.get('duplicate', False),
            'hash': event.get('hash'),
        })
        prompt=('You are a generic source-document completeness judge. Do not extract business facts. '
                'Inspect the current screenshot and ordered capture metadata. Return exactly three lines: '
                'SOURCE_VIEW=TRUE|FALSE|UNCERTAIN, CAPTURE_STATUS=CONTINUE|COMPLETE|UNCERTAIN, '
                'and CAPTURE_EVIDENCE=short reason. '
                'SOURCE_VIEW=TRUE only when the source document being read is the frontmost visible content; '
                'the target application, a spreadsheet, an open-file dialog, or an unrelated window is FALSE. '
                'COMPLETE only when SOURCE_VIEW=TRUE and the final page/document end is visibly reached and no unseen region remains; '
                'duplicate or unchanged screenshots alone are not sufficient. '
                'A document may be one page, but the current screenshot must visibly show its end. '
                'Use the ordered metadata as supporting evidence, not as a substitute for the screenshot. '
                f'Capture history so far: {json.dumps(cumulative[-40:], ensure_ascii=False)}. '
                f'Unique screenshot count: {len(seen_hashes)}. '
                + (f'The expected source document name is: {args.source_name}. ' if args.source_name else '')
                + 'Do not infer completeness from the task instruction or business content.')
        data={}
        source_view='UNCERTAIN'
        try: 
            data=ask(args.base_url,args.model,key,prompt,image); msg=data.get('choices',[{}])[0].get('message',{}); raw=msg.get('content') or msg.get('reasoning_content') or ''
            source_view=(re.search(r'SOURCE_VIEW\s*=\s*(TRUE|FALSE|UNCERTAIN)',str(raw),re.I) or [None,'UNCERTAIN'])[1].upper()
            status=(re.search(r'CAPTURE_STATUS\s*=\s*(CONTINUE|COMPLETE|UNCERTAIN)',str(raw),re.I) or [None,'UNCERTAIN'])[1].upper()
            if status == 'COMPLETE' and source_view != 'TRUE':
                status = 'UNCERTAIN'
                raw = str(raw) + f'\nHOST_OVERRIDE=UNCERTAIN_SOURCE_VIEW_{source_view}'
            # A missing image has no visual evidence. A duplicate event is
            # different: it is resolved above to the actual PNG represented
            # by the duplicate hash and remains valid current-state evidence.
            if status == 'COMPLETE' and not image.is_file():
                status = 'UNCERTAIN'
                raw = str(raw) + '\nHOST_OVERRIDE=UNCERTAIN_NO_FRESH_SCREENSHOT'
        except Exception as exc: raw=''; status='UNCERTAIN'; error=repr(exc)
        else: error=None
        results.append({'sequence':event.get('sequence'),'step':event.get('step'),'screenshot':event.get('screenshot'),'source_view':source_view if 'source_view' in locals() else 'UNCERTAIN','status':status,'raw':raw,'error':error,'usage':data.get('usage',{})})
    totals={}
    for row in results:
        for key_name, value in (row.get('usage') or {}).items():
            if isinstance(value, (int,float)): totals[key_name]=totals.get(key_name,0)+value
    summary={
        'last_status': results[-1]['status'] if results else 'UNCERTAIN',
        'unique_screenshots': len(seen_hashes),
        'capture_records': len(events),
        'judged_records': len(results),
        'model_usage': totals,
        'complete_count': sum(row['status']=='COMPLETE' for row in results),
    }
    args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps({'schema':'source-capture-judge-v2','summary':summary,'results':results},ensure_ascii=False,indent=2)+'\n'); print(json.dumps({'records':len(results),'summary':summary,'out':str(args.out)},ensure_ascii=False))

if __name__=='__main__': main()
