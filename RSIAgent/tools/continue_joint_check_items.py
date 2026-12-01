#!/usr/bin/env python3
"""Continue saved joint subgroups with one concurrent generation call per subgroup.

Stops before evidence strength assessment and scoring. No subgroup regeneration,
known missing-attribute hint, evaluator, Actor or final artifact enters requests.
"""
from copy import deepcopy
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from mam.filled_field_batch import _batch_refs
from mam.structured_citation import bind_record_field_ref
from mam.hierarchical_check_review import LEAF_GENERATION_PROMPT,prefix_leaf_output,failed_leaf
from mam.store import atomic_json
from tools.run_parallel_field_review import execute
from tools.run_summary_check_pipeline import validate_candidates


def make_jobs(joint,context,out):
    light=[{'id':g['id'],'label':g['label'],'operation':g['operation'],'scope':g['scope'],
        'subgroups':[{k:s[k] for k in ('id','category_key','label','scope')} for s in g['subgroups']]}
        for g in joint['groups']]
    jobs=[]
    for group in joint['groups']:
        for subgroup in group['subgroups']:
            packet={'batch_id':subgroup['id'],'task':deepcopy(context['task']),
                'materials':deepcopy(context['materials']),
                'assigned_group':{k:group[k] for k in ('id','label','operation','scope','requirement_refs')},
                'assigned_subgroup':{k:subgroup[k] for k in ('id','category_key','label','scope')},
                'all_groups':light,'existing_checks_supplied':False,'known_omissions_supplied':False}
            jobs.append({'packet':packet,'prompt':LEAF_GENERATION_PROMPT,
                'role':'generate_checks_only','output':str(Path(out)/'generation'/subgroup['id'])})
    return jobs


def bind_generation_ref(ref,bundle):
    """Bind an existing record/JSON-field path without editing quoted bytes."""
    return bind_record_field_ref(ref,bundle)


def merge(joint,responses,bundle):
    raw={'groups':deepcopy(joint['groups']),'evidence':[],'open_questions':[],
         'limitations':[],'generation_errors':[],'generation_citation_normalizations':[]}
    for group in raw['groups']:
        for sub in group['subgroups']:
            reply=responses.get(sub['id'],{});value=reply.get('raw',{})
            error=reply.get('error')
            if not error and (not isinstance(value.get('items'),list) or not value['items']):
                error='Model omitted this subgroup checks'
            if error:
                raw['generation_errors'].append({'subgroup':sub['id'],'error':error})
                item=failed_leaf(group,sub,error);item.pop('review',None)
                sub['items']=[item];continue
            proposal=prefix_leaf_output(value,sub['id']);sub['items']=proposal['items']
            for item in sub['items']:
                item.pop('review',None);item['evidence_ids']=[];refs=[]
                for ref in item.get('generation_refs',[]):
                    try:
                        if bundle['sources'][ref['source_id']]['kind'] not in {'initial_asset','task_instruction'}:
                            raise ValueError('Noninitial source in generation citation')
                        bound,normalization=bind_generation_ref(ref,bundle);refs+=bound
                        if normalization:raw['generation_citation_normalizations'].append({'item_id':item['id'],**normalization})
                    except (ValueError,KeyError,TypeError) as exc:
                        raw['generation_errors'].append({'item_id':item['id'],'ref':ref,'error':str(exc)})
                # Candidate-location citations, not evidence-strength units.
                item['evidence_refs']=refs
            raw['limitations'].extend(proposal.get('limitations',[]))
    tree=validate_candidates(bundle,raw)
    for g in tree['groups']:
        for sub in g['subgroups']:
            original=next(s for jg in joint['groups'] for s in jg['subgroups'] if s['id']==sub['id'])
            sub['category_key']=original['category_key'];sub['scope']=original['scope']
            sub['asset_source_ids']=sorted({r['source_id'] for r in original.get('source_refs',[])
                if bundle['sources'][r['source_id']]['kind']=='initial_asset'})
            for item in sub['items']:
                item['generation_refs']=item.pop('evidence_refs')
                item['scoring_performed']=False
    tree['generation_errors']=raw['generation_errors']
    tree['generation_citation_normalizations']=raw['generation_citation_normalizations']
    return raw,tree


def paired_categories(tree):
    by_key={}
    for group in tree['groups']:
        for sub in group['subgroups']:
            assets=set(sub.get('asset_source_ids',[]))|{r['source_id'] for i in sub['items'] for r in i['generation_refs']
                    if r['source_id']!='task_instruction'}
            by_key.setdefault(sub['category_key'],[]).append({'group_id':group['id'],
                'group_label':group['label'],'operation':group['operation'],'subgroup_id':sub['id'],
                'label':sub['label'],'scope':sub['scope'],'asset_source_ids':sorted(assets),
                'items':[{'id':i['id'],'label':i['label'],'expected_condition':i['expected_condition'],
                          'scope':i['scope'],'applicability':i['applicability']} for i in sub['items']]})
    return [{'category_key':k,'instances':v,'same_name':len({s['label'] for s in v})==1,
             'shared_asset_source_ids':sorted(set.intersection(*(set(s['asset_source_ids']) for s in v))),
             'semantic_item_correspondence_evaluated':False}
            for k,v in by_key.items() if len(v)>1]


def render(tree):
    lines=['联合小类后的检查项生成（全部保留；未取证打分，未运行补充插件）']
    for g in tree['groups']:
        lines.append('\n大类：'+g['label']+' ['+g['operation']+']')
        for sub in g['subgroups']:
            lines.append('├─ 小类：'+sub['label']+' ['+sub['category_key']+']')
            for i in sub['items']:
                lines.append('│  ├─ '+i['id']+' '+i['label']+' ['+i['applicability']+']')
                lines.append('│  │  候选要求：'+i['expected_condition'])
                lines.append('│  │  范围：'+i['scope'])
    return '\n'.join(lines)+'\n'


def run(joint_dir,output):
    joint_dir=Path(joint_dir).resolve(strict=True);out=Path(output).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new output directory')
    out.mkdir(parents=True);(out/'empty_workspace').mkdir()
    os.environ.update(CODEX_RELAY_CWD=str(out/'empty_workspace'),
        RSIAGENT_CODEX_RELAY_WORKSPACE=str(out/'model_transport'))
    joint_path=joint_dir/'RESULT.json';joint=json.loads(joint_path.read_text())
    manifest=json.loads((joint_dir/'input_manifest.json').read_text());source=Path(manifest['source_run'])
    context_path=source/'check_generation/scope_identification_input.json'
    if sha256(context_path.read_bytes()).hexdigest()!=manifest['source_context_sha256']:
        raise ValueError('Joint-classification input changed')
    context=json.loads(context_path.read_text());bundle=json.loads((source/'evidence_bundle.json').read_text())
    for m in context['materials']:
        if m['role']!='initial_asset' or sha256(m['observed_text'].encode()).hexdigest()!=bundle['sources'][m['source_id']]['content_sha256']:
            raise ValueError('Unexpected material in generation context')
    atomic_json(out/'input_manifest.json',{'joint_result':str(joint_path),
        'joint_result_sha256':sha256(joint_path.read_bytes()).hexdigest(),
        'source_context':str(context_path),'source_context_sha256':manifest['source_context_sha256'],
        'asset_bundle':str(source/'evidence_bundle.json')})
    jobs=make_jobs(joint,context,out)
    for j in jobs:
        folder=Path(j['output']);folder.mkdir(parents=True);(folder/'prompt.txt').write_text(j['prompt'])
    started=time.monotonic();atomic_json(out/'execution.json',{'status':'GENERATING_CHECK_ITEMS',
        'subgroups':len(jobs),'model_requests':len(jobs),'concurrency_cap':None,
        'scoring_performed':False,'supplement_plugin_run':False})
    print('START',len(jobs),'concurrent subgroup check-generation requests; no policy cap',flush=True)
    responses=execute(jobs,len(jobs));raw,tree=merge(joint,responses,bundle)
    atomic_json(out/'responses.json',responses);atomic_json(out/'raw_checks.json',raw)
    atomic_json(out/'CHECK_TREE.json',tree);atomic_json(out/'SHARED_SUBGROUPS.json',paired_categories(tree))
    (out/'CHECK_TREE.txt').write_text(render(tree))
    status={'status':'COMPLETE','seconds':time.monotonic()-started,'model_calls':len(jobs),
        'major_groups':len(tree['groups']),'subgroups':len(jobs),'checks':tree['leaves'],
        'all_candidates_retained':tree['retained_candidates']==tree['leaves'],
        'generation_errors':len(tree['generation_errors']),
        'citation_errors':len(tree['validation_errors'])+sum('ref' in e for e in tree['generation_errors']),
        'citation_format_normalizations':len(tree['generation_citation_normalizations']),
        'concurrency_cap':None,'subgroups_regenerated':False,'scoring_performed':False,
        'supplement_plugin_run':False,'actor_executed':False,'grader_read':False}
    atomic_json(out/'execution.json',status);print(json.dumps(status,ensure_ascii=False),flush=True)
    return tree


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('joint_dir',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.joint_dir,a.output)
