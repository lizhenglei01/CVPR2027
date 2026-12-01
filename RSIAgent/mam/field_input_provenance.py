"""Conservative input provenance over the offline ledger, without execution.

Assignments in code establish attempted inputs only. A successful whole program,
matching text elsewhere or a whole-form POST never independently confirms a
particular write. A confirming observation must expose the same control ID and
value after that action. This initial backend supports literal DOM maps only;
dynamic templates remain explicitly unresolved navigation leads.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re

from mam.offline_step_ledger import read_indexed_file


def _balanced(text,start):
    depth=0;quote=None;escape=False
    for i in range(start,len(text)):
        char=text[i]
        if quote:
            if escape:escape=False
            elif char=='\\':escape=True
            elif char==quote:quote=None
        elif char in "\"'":quote=char
        elif char=='{':depth+=1
        elif char=='}':
            depth-=1
            if depth==0:return text[start:i+1]
    raise ValueError('Unclosed literal map')


def literal_dom_maps(code):
    """Extract linked JS map/setter patterns from Python string constants."""
    try:tree=ast.parse(code)
    except SyntaxError:return [],['Unsupported program syntax']
    attempts=[];gaps=[]
    for node in ast.walk(tree):
        if not isinstance(node,ast.Constant) or not isinstance(node.value,str):continue
        text=node.value
        if not re.search(r'getElementById\(\s*id\s*\)',text) or not re.search(r'\.value\s*=\s*val\b',text):continue
        matched=False
        for match in re.finditer(r'\b(?:let|const|var)\s+(\w+)\s*=\s*\{',text):
            variable=match.group(1)
            if not re.search(r'Object\.entries\(\s*'+re.escape(variable)+r'\s*\)',text):continue
            try:
                literal=_balanced(text,match.end()-1)
                try:values=json.loads(literal)
                except ValueError:values=ast.literal_eval(literal)
                if not isinstance(values,dict) or not all(isinstance(k,str) and type(v) in {str,int,float,bool} for k,v in values.items()):
                    raise ValueError('Non-scalar DOM map')
            except (ValueError,SyntaxError):continue
            matched=True
            for control,value in values.items():
                attempts.append({'control_id':control,'attempted_value':value,'program_line':node.lineno,
                    'assignment_quote':literal,'setter_pattern_quote':'Object.entries('+variable+')',
                    'basis':'LITERAL_MAP_AND_DOM_VALUE_SETTER','particular_assignment_executed':False})
        if not matched:gaps.append('Dynamic DOM setter template at program line '+str(node.lineno))
    return attempts,list(dict.fromkeys(gaps))


def recover_static_dom_attempts(code):
    """Expand only literal Python loops/string construction; never execute code."""
    tree=ast.parse(code);batches=[];gaps=[]
    def value(n,env):
        if isinstance(n,ast.Constant):return n.value
        if isinstance(n,ast.Name):return env[n.id]
        if isinstance(n,(ast.List,ast.Tuple)):return [value(x,env) for x in n.elts]
        if isinstance(n,ast.Dict):return {value(k,env):value(v,env) for k,v in zip(n.keys,n.values)}
        if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Add):return value(n.left,env)+value(n.right,env)
        if isinstance(n,ast.JoinedStr):return ''.join(str(value(x.value,env)) if isinstance(x,ast.FormattedValue) else x.value for x in n.values)
        if isinstance(n,ast.Compare) and len(n.ops)==1:
            a,b=value(n.left,env),value(n.comparators[0],env)
            if isinstance(n.ops[0],ast.Lt):return a<b
            if isinstance(n.ops[0],ast.Eq):return a==b
        if isinstance(n,ast.IfExp):return value(n.body if value(n.test,env) else n.orelse,env)
        if isinstance(n,ast.Call):
            if isinstance(n.func,ast.Name) and n.func.id=='enumerate':return list(enumerate(value(n.args[0],env)))
            if isinstance(n.func,ast.Attribute) and n.func.attr=='dumps' and isinstance(n.func.value,ast.Name) and n.func.value.id=='json':return json.dumps(value(n.args[0],env))
            if isinstance(n.func,ast.Attribute) and n.func.attr=='replace':return value(n.func.value,env).replace(value(n.args[0],env),value(n.args[1],env))
        raise ValueError('Unsupported static expression')
    def bind(target,v,env):
        if isinstance(target,ast.Name):env[target.id]=v
        elif isinstance(target,(ast.Tuple,ast.List)):
            for t,x in zip(target.elts,v):bind(t,x,env)
    def script_inputs(script):
        result,_=literal_dom_maps('script='+repr(script))
        # Object.entries may directly contain a substituted literal dictionary.
        if re.search(r'getElementById\(\s*id\s*\)',script) and re.search(r'\.value\s*=\s*val\b',script):
            for m in re.finditer(r'Object\.entries\(\s*\{',script):
                try:
                    text=_balanced(script,m.end()-1)
                    try:d=json.loads(text)
                    except ValueError:d=ast.literal_eval(text)
                    result.extend({'control_id':k,'attempted_value':v,'assignment_quote':text,
                        'basis':'STATIC_SUBSTITUTED_DOM_MAP','particular_assignment_executed':False}
                        for k,v in d.items() if isinstance(k,str) and type(v) in {str,int,float,bool})
                except (ValueError,SyntaxError,AttributeError):pass
        for m in re.finditer(r'(?:let|const|var)\s+(\w+)\s*=\s*document\.getElementById\([\"\']([^\"\']+)[\"\']\)\s*;',script):
            tail=script[m.end():];assignment=re.search(r'\b'+re.escape(m.group(1))+r'\.value\s*=\s*',tail)
            if assignment:
                try:v,_=json.JSONDecoder().raw_decode(tail[assignment.end():])
                except ValueError:continue
                result.append({'control_id':m.group(2),'attempted_value':v,
                    'assignment_quote':m.group(0)+tail[:assignment.end()+len(json.dumps(v))],
                    'basis':'STATIC_CONTROL_VALUE_ASSIGNMENT','particular_assignment_executed':False})
        return result
    def walk(statements,env):
        for stmt in statements:
            if isinstance(stmt,ast.Assign):
                try:v=value(stmt.value,env)
                except (ValueError,KeyError,TypeError,IndexError,AttributeError):
                    for t in stmt.targets:
                        if isinstance(t,ast.Name):env.pop(t.id,None)
                else:
                    for t in stmt.targets:bind(t,v,env)
            elif isinstance(stmt,ast.For):
                try:items=value(stmt.iter,env)
                except (ValueError,KeyError,TypeError,IndexError,AttributeError):continue
                if len(items)>100:raise ValueError('Static loop budget exceeded')
                for item in items:
                    child=dict(env);bind(stmt.target,item,child);walk(stmt.body,child)
            elif isinstance(stmt,ast.Expr):
                for call in ast.walk(stmt):
                    if not isinstance(call,ast.Call) or not isinstance(call.func,ast.Name) or call.func.id!='ev' or len(call.args)<2:continue
                    try:script=value(call.args[1],env)
                    except (ValueError,KeyError,TypeError,IndexError,AttributeError):continue
                    if not isinstance(script,str):continue
                    inputs=script_inputs(script)
                    if inputs:batches.append({'program_line':stmt.lineno,'inputs':inputs,
                        'static_context': {k:v for k,v in env.items() if type(v) in {str,int,float,bool}},
                        'analysis':'FINITE_STATIC_EXTRACTION_NOT_EXECUTION_CONFIRMATION'})
    walk(tree.body,{})
    return batches


def _id_values(value):
    if isinstance(value,dict):
        if isinstance(value.get('id'),str) and 'value' in value:yield value['id'],value['value']
        for v in value.values():yield from _id_values(v)
    elif isinstance(value,list):
        for v in value:yield from _id_values(v)


def _snapshots(text):
    # Only complete JSON values on a trace line are recognized. No regex quote
    # hit or Agent prose is upgraded to an observed control value.
    for line_no,line in enumerate(text.splitlines(),1):
        positions=[p for p in (line.find('{'),line.find('[')) if p>=0]
        for start in sorted(positions):
            try:value,end=json.JSONDecoder().raw_decode(line[start:])
            except ValueError:continue
            yield line_no,value
            break


def identify_input_provenance(ledger):
    rows=[];unresolved=[]
    by_iteration={s['iteration']:s for s in ledger['steps']}
    for event in ledger['events'].values():
        if event['kind']!='program' or event.get('language')!='py':continue
        relative=event['source_ref']['relative_path']
        # The index already bounds files; retrieve the complete saved code,
        # without executing it or feeding any verdict into inference.
        rec=ledger['files'][relative]
        if rec['bytes']>20000:
            unresolved.append({'event_ref':event['ref'],'reason':'Program exceeds initial literal-parser limit'});continue
        code=read_indexed_file(ledger,relative,max_chars=20000)['text']
        attempts,gaps=literal_dom_maps(code)
        for gap in gaps:unresolved.append({'event_ref':event['ref'],'reason':gap})
        # Observations from the SAME step may occur before the assignment.
        # They are recorded as matches only, never post-write confirmation.
        step=by_iteration[event['iters']]
        matches=[]
        for ref in step['events']:
            observed=ledger['events'][ref]
            if observed['kind']!='program_output':continue
            path=observed['source_ref']['relative_path'];record=ledger['files'][path]
            if record['bytes']>20000:continue
            text=read_indexed_file(ledger,path,max_chars=20000)['text']
            for line_no,value in _snapshots(text):
                for control,actual in _id_values(value):
                    matches.append({'control_id':control,'value':actual,'event_ref':ref,
                        'line':line_no,'source_ref':observed['source_ref'],
                        'after_assignment_independently_verified':False})
        for attempt in attempts:
            matching=[m for m in matches if m['control_id']==attempt['control_id'] and m['value']==attempt['attempted_value']]
            rows.append({**attempt,'actor_event_ref':event['ref'],'iteration':event['iters'],
                'source_ref':event['source_ref'],'program_execution_status':event['execution_status'],
                'origin':'ACTOR_ASSIGNMENT_ATTEMPT','final_value_origin':'UNKNOWN',
                'candidate_control_observations':matching,
                'task_requires_actor_input':'UNKNOWN','eligible_for_fill_review':False,
                'needs':['Bind UI control to saved form field and task input requirement.',
                         'Confirm post-write value and distinguish later automatic/Actor overwrites.']})
    return {'schema':'field_input_provenance_v1','run_id':ledger['run_id'],
        'fields':rows,'unresolved_parsing':unresolved,'model_calls':0,
        'whole_form_payload_is_manual_input_proof':False,'field_origins_fully_resolved':False,
        'limitations':['This parser currently recognizes Python string literals containing linked JS DOM maps.',
            'Dynamic loops/concatenations, saved-state field mapping and application dependency rules are not resolved.',
            'No same-step value match is assumed to occur after a write; no field is admitted to FILL yet.']}
