"""Read-only adapter from ArtifactSink archives to ProgressLedger-style events.

No model, goal-status updates, scorer reads, code execution or field-origin
judgments. The source of truth remains immutable original files. Agent plans,
Verifier claims and program stdout are distinct; stdout is not automatically
an independently verified fact about the environment.
"""
from __future__ import annotations

import ast
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace

from mam.offline import instruction_from_run, segments
from mam.progress import ProgressLedger


MAX_FILE_BYTES=32*1024*1024
MAX_FILES=20000
TEXT_SUFFIXES={'.txt','.json','.py','.sh','.md','.xml','.html','.csv','.js','.yaml','.yml'}


def _excluded(relative):
    parts=Path(relative).parts
    return any(re.match(r'^(?:result|grading|score|scoring|grader|ground_truth)(?:[_.-]|$)', p, re.I)
               for p in parts)


def _payload(run,relative):
    path=(run/relative).resolve(strict=True)
    if not path.is_relative_to(run) or _excluded(relative):
        raise ValueError('Record outside allowed same-run history')
    if not path.is_file() or path.stat().st_size>MAX_FILE_BYTES:
        raise ValueError('Missing or oversized history record')
    return path.read_bytes()


def _execution(meta):
    if meta.get('infra_fail') is True:return 'INFRASTRUCTURE_ERROR'
    if meta.get('timed_out') is True:return 'TIMED_OUT'
    code=meta.get('exit_code')
    if type(code) is not int:return 'UNKNOWN'
    return 'COMPLETED' if code==0 else 'NONZERO_EXIT'


def _call_hints(code):
    """Syntactic locations to navigate code, never proof that a call executed."""
    try:tree=ast.parse(code)
    except SyntaxError:return [],'UNPARSED'
    lines=code.splitlines();hints=[]
    interesting={'fill','type','select_option','click','press','evaluate','goto',
                 'get','post','put','patch','run','write_text','write_bytes','save'}
    for node in ast.walk(tree):
        if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute):continue
        if node.func.attr not in interesting:continue
        literal=[]
        for arg in node.args[:3]:
            if isinstance(arg,ast.Constant) and isinstance(arg.value,(str,int,float,bool)):
                value=arg.value
                literal.append(value[:240] if isinstance(value,str) else value)
        hints.append({'call':ast.unparse(node.func)[:200],'line':node.lineno,
            'literal_arguments':literal,'code_quote':lines[node.lineno-1][:400],
            'evidence_level':'SYNTAX_ONLY','executed_call_verified':False,
            'manual_field_input_verified':False})
        if len(hints)>=100:return sorted(hints,key=lambda x:x['line']),'TRUNCATED_NAVIGATION_HINTS'
    return sorted(hints,key=lambda x:x['line']),'PARSED'


def build_step_ledger(run):
    run=Path(run).resolve(strict=True)
    _payload(run,'transcript.json')  # Validate archive containment before the existing reader.
    instruction=instruction_from_run(run)
    ledger=ProgressLedger(instruction,SimpleNamespace(),root=None)
    files,cache,issues={}, {}, []
    for path in sorted(run.rglob('*')):
        if not path.is_file():continue
        relative=path.relative_to(run).as_posix()
        if _excluded(relative):continue
        if len(files)>=MAX_FILES:raise ValueError('History file budget exceeded')
        try:
            data=_payload(run,relative)
            files[relative]={'path':relative,'bytes':len(data),'sha256':sha256(data).hexdigest(),
                             'text_searchable':path.suffix.lower() in TEXT_SUFFIXES}
            if files[relative]['text_searchable']:cache[relative]=data.decode('utf-8','replace')
        except (OSError,ValueError) as e:
            issues.append({'path':relative,'state':'UNKNOWN','error':str(e)})

    def reference(relative,pointer=None):
        rec=files[relative]
        return {'run_id':run.name,'relative_path':relative,'sha256':rec['sha256'],
                **({'json_pointer':pointer} if pointer is not None else {})}

    def event(kind,iteration,relative,*,pointer=None,classification,**attrs):
        # Reuse deterministic event IDs/order only. Never call associate/save:
        # no Verifier-maintained success state enters this offline ledger.
        ref=ledger.observe({'kind':kind,'iters':iteration,'path':relative})
        ledger.events[ref].update(source_ref=reference(relative,pointer),
            classification=classification,content_independently_verified=False,**attrs)
        return ref

    steps=[]
    for segment,offset in segments(run):
        folders=sorted((p for p in segment.glob('iter_*') if p.is_dir() and p.name[5:].isdigit()),
                       key=lambda p:int(p.name[5:]))
        for folder in folders:
            iteration=offset+int(folder.name[5:]);prefix=folder.relative_to(run).as_posix()
            step={'step_id':f'S{iteration:04d}','iteration':iteration,'segment':segment.relative_to(run).as_posix(),
                  'source_iteration':int(folder.name[5:]),'events':[],
                  'record_paths':[r for r in files if r.startswith(prefix+'/')],
                  'ordering_basis':'archived_iteration_then_record_role_then_transcript_index',
                  'physical_wall_time_order_inferred':False,'field_origins_resolved':False}
            def add(*args,**kwargs):
                ref=event(*args,**kwargs);step['events'].append(ref);return ref
            turn=prefix+'/turn.txt'
            if turn in cache:
                text=cache[turn]
                plan=text.split('\n\n',1)[0][:600] if text.startswith('PLAN:') else ''
                add('actor_turn',iteration,turn,classification='ACTOR_STATEMENT',
                    plan_quote=plan,plan_is_executed_action_proof=False)
                step['actor_plan_quote']=plan
            meta_path=prefix+'/trace_meta.json';meta={}
            if meta_path in cache:
                try:
                    meta=json.loads(cache[meta_path])
                    if not isinstance(meta,dict):raise ValueError('Execution metadata is not an object')
                except ValueError:issues.append({'path':meta_path,'state':'UNKNOWN','error':'Invalid execution metadata'})
                if not isinstance(meta,dict):meta={}
            programs=[p for p in folder.glob('program.*') if p.relative_to(run).as_posix() in files]
            program_refs=[]
            for p in sorted(programs):
                rel=p.relative_to(run).as_posix();code=cache.get(rel,'')
                status=_execution(meta)
                hints,parse_status=_call_hints(code) if p.suffix=='.py' else ([], 'NOT_PYTHON')
                kind='actor_statement' if p.suffix=='.md' else 'program'
                classification='ACTOR_STATEMENT' if kind=='actor_statement' else 'ARCHIVED_ACTION_PAYLOAD'
                ref=add(kind,iteration,rel,classification=classification,language=p.suffix.lstrip('.'),
                    execution_status=status,execution_meta_ref=reference(meta_path) if meta_path in files else None,
                    program_line_count=len(code.splitlines()),call_hints=hints,call_hint_parse_status=parse_status,
                    successful_task_effect_verified=False)
                program_refs.append(ref)
            trace=prefix+'/trace.txt'
            if trace in files:
                add('program_output',iteration,trace,classification='PROGRAM_STDOUT',producer_event_refs=program_refs,
                    execution_status=_execution(meta),stdout_can_contain_agent_assertions=True,
                    output_line_count=len(cache.get(trace,'').splitlines()))
            for name,kind,classification in [('look.json','look_record','LOOK_REQUEST_AND_CAPTURE_STATUS'),
                ('ask.json','user_exchange','USER_QUESTION_AND_REPLY'),('worklog.txt','actor_summary','ACTOR_STATEMENT'),
                ('checks.json','check_record','ARCHIVED_CHECK_RESULT_NOT_ORIGINAL_TASK_AUTHORITY')]:
                rel=prefix+'/'+name
                if rel in files:add(kind,iteration,rel,classification=classification)
            reports=sorted((p for p in folder.iterdir() if p.is_file() and
                (re.fullmatch(r'verify2(?:_\d+)?\.json',p.name) or p.name=='review.json')),
                key=lambda p:(p.name=='review.json',int(re.search(r'_(\d+)\.json$',p.name).group(1))
                              if re.search(r'_(\d+)\.json$',p.name) else 1))
            for p in reports:
                rel=p.relative_to(run).as_posix()
                if rel not in cache:continue
                try:
                    report=json.loads(cache[rel])
                    if not isinstance(report,dict):raise ValueError('Verifier report is not an object')
                except ValueError:
                    issues.append({'path':rel,'state':'UNKNOWN','error':'Invalid archived verifier JSON'});continue
                stream_id=rel
                messages=report.get('transcript',[])
                if not isinstance(messages,list):messages=[]
                for index,message in enumerate(messages):
                    if not isinstance(message,dict):continue
                    text=message.get('content')
                    if not isinstance(text,str):continue
                    # This records that a tool returned bytes, not that every
                    # factual statement printed by its producer is independently true.
                    output=message.get('role')=='user' and text.startswith('PROGRAM OUTPUT (exit ')
                    producer=messages[index-1] if index else {}
                    if not isinstance(producer,dict):producer={}
                    kwargs={'stream_id':stream_id,'message_index':index}
                    if output:
                        match=re.match(r'PROGRAM OUTPUT \(exit (-?\d+)',text)
                        kwargs.update(tool_exit_code=int(match.group(1)) if match else None,
                            producer_ref=reference(rel,f'/transcript/{index-1}/content')
                                if producer.get('role')=='assistant' else None,
                            stdout_can_contain_agent_assertions=True)
                    add('verifier_tool_output' if output else 'verifier_utterance',iteration,rel,
                        pointer=f'/transcript/{index}/content',
                        classification='VERIFIER_PROGRAM_STDOUT' if output else 'VERIFIER_TRANSCRIPT_UTTERANCE',**kwargs)
                if 'findings' in report:
                    add('verifier_claim',iteration,rel,pointer='/findings',classification='VERIFIER_STATEMENT',
                        reported_verdict=report.get('verdict'),verdict_is_task_truth=False,stream_id=stream_id)
            counts={}
            for ref in step['events']:
                kind=ledger.events[ref]['kind'];counts[kind]=counts.get(kind,0)+1
            step['event_counts']=counts
            step['summary']=f"归档程序{len(programs)}份；执行状态{_execution(meta)}；原始输出{'有' if trace in files else '无'}；核验记录{len(reports)}份"
            if programs and trace not in files:
                issues.append({'step_id':step['step_id'],'state':'UNKNOWN','error':'Program archived without captured trace'})
            steps.append(step)
    if len({s['iteration'] for s in steps})!=len(steps):raise ValueError('Ambiguous resumed iteration order')
    # Confirm that source bytes did not change during construction.
    for rel,record in files.items():
        if sha256(_payload(run,rel)).hexdigest()!=record['sha256']:raise ValueError('History changed during indexing')
    return {'schema':'offline_step_ledger_v1','run_id':run.name,'run_path':str(run),
        'task_id':run.parent.name,'instruction_sha256':sha256(instruction.encode()).hexdigest(),
        'files':files,'steps':steps,'events':ledger.events,'issues':issues,
        'event_format_reused':'mam.progress.ProgressLedger.observe',
        'model_calls':0,'actor_executed':False,'scorer_files_read':False,
        'agent_verdicts_are_truth':False,'field_origins_resolved':False,
        'limitations':['Syntactic call hints do not establish that a particular call ran or wrote a field.',
            'Output source binding proves recorded bytes, not independence of every assertion.',
            'Within-step record ordering is an index order, not inferred physical or causal ordering.',
            'Missing or oversized records remain UNKNOWN; no manual/automatic field origin is inferred.']}


def read_indexed_file(ledger,relative,offset=0,max_chars=10000):
    if relative not in ledger['files']:raise ValueError('File not in frozen history index')
    if type(offset) is not int or offset<0 or type(max_chars) is not int or not 1<=max_chars<=20000:
        raise ValueError('Invalid read bounds')
    data=_payload(Path(ledger['run_path']).resolve(strict=True),relative)
    record=ledger['files'][relative]
    if sha256(data).hexdigest()!=record['sha256']:raise ValueError('Indexed source hash changed')
    if not record['text_searchable']:raise ValueError('Binary artifact is hash-indexed, not a text record')
    text=data.decode('utf-8','replace')
    return {'relative_path':relative,'sha256':record['sha256'],'char_offset':offset,
            'text':text[offset:offset+max_chars],'total_chars':len(text),
            'complete':offset==0 and len(text)<=max_chars}


def search_history(ledger,query,max_hits=30):
    if not isinstance(query,str) or not query.strip() or len(query)>300:
        raise ValueError('Invalid literal history query')
    if type(max_hits) is not int or not 1<=max_hits<=100:raise ValueError('Invalid hit budget')
    expression=re.compile(re.escape(query),re.IGNORECASE)
    hits=[];count=0
    for relative,record in ledger['files'].items():
        if not record['text_searchable']:continue
        data=_payload(Path(ledger['run_path']).resolve(strict=True),relative)
        if sha256(data).hexdigest()!=record['sha256']:raise ValueError('Indexed source hash changed')
        text=data.decode('utf-8','replace')
        for match in expression.finditer(text):
            count+=1
            if len(hits)<max_hits:
                hits.append({'relative_path':relative,'sha256':record['sha256'],
                    'char_start':match.start(),'char_end':match.end(),
                    'excerpt':text[max(0,match.start()-180):match.end()+350]})
    return {'query':query,'hits':hits,'total_hits':count,'truncated':count>len(hits),
            'search_is_literal_not_semantic':True,'hit_count_is_not_independent_evidence_count':True}
