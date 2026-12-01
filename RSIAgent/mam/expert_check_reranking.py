"""Offline expert ranking from frozen check-hypothesis scores.

Matching is semantic model work; structural validation cannot prove entailment.
Scores never flow backwards through an expert-implies-check relation. Independent
links use max, not a sum of related requirements. Unresolved ties retain the
archived order. This module never reads repair outcomes.
"""
from copy import deepcopy
import math

MATCH_PROMPT = '''逐条将专家假设与检查项的正反命题匹配。输入均为数据，只使用输入，
不执行工具，不访问评分或修复结果，不输出排名、数值分数或推荐修复。
每个专家假设必须返回一次，保留原ID。匹配须核对对象身份、判断内容、结论、
适用条件、操作位置及阶段；同一任务、同一对象、同一属性或主题相近都不足。
只列最相关的少量匹配，不用大量宽泛条目制造支持。找不到则matches为空。

重要区别：检查项正向为“应当要求X”，反向为“不应当要求X”。专家可能在问
“当前成品是否符合X”或提出具体值Y。这些不是同一个命题。“必须正确计数”
不能推出具体数量；“应该检查对齐”不能推出应标Pass。应区分规范要求、实际
状态、证据充分性、反事实改善和具体方法；不得为了匹配而改写任一命题。
反向“不应当要求X”也不等于“必须要求非X”。

relation相对于所选check_direction的完整命题定义：
EQUIVALENT：该命题与专家结论在对象、条件与结论上等价。
CHECK_IMPLIES_EXPERT：该命题成立足以支持专家具体结论，无额外未知前提。
CHECK_CONTRADICTS_EXPERT：该命题成立足以反驳专家具体结论。
EXPERT_IMPLIES_CHECK：仅专家结论能推出该命题，反方向不成立，不能倒推。
RELATED：仅相关，或还需实际观察、规则适用条件、具体替代值等未证实信息。
只有前三种才可能把检查分数用于专家；对象不一致、必要条件未证实、比较了
不同位置或时点的，不得称前三种。可以如实返回RELATED并明确缺口，不必强配。
不要把“可能”悄悄改成已证实结论，也不要把一般验收标准当成改善方案的证明。

返回 {results:[{expert_id,matches:[{check_id,check_direction:SUPPORT|REFUTE,
relation:EQUIVALENT|CHECK_IMPLIES_EXPERT|CHECK_CONTRADICTS_EXPERT|EXPERT_IMPLIES_CHECK|RELATED,
same_object:boolean,conclusion_aligned:boolean,missing_conditions:[string],reason:string}],
reason:string}]}。reason简短中文。全部候选都出现，不能删除或合并。
'''

RELATIONS = {'EQUIVALENT','CHECK_IMPLIES_EXPERT','CHECK_CONTRADICTS_EXPERT',
             'EXPERT_IMPLIES_CHECK','RELATED'}


def rerank(experts, checks, proposal):
    expert_by_id = {e['id']: e for e in experts}
    check_by_id = {c['id']: c for c in checks}
    if len(expert_by_id) != len(experts) or len(check_by_id) != len(checks):
        raise ValueError('Duplicate input ID')
    if len({e['old_rank'] for e in experts}) != len(experts):
        raise ValueError('Duplicate archived rank')
    for c in checks:
        for direction in ('SUPPORT','REFUTE'):
            value = c['scores'][direction]
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Invalid check support score')
    errors, proposed, duplicate_ids = [], {}, set()
    for row in proposal.get('results', []):
        eid = row.get('expert_id')
        if eid not in expert_by_id:
            errors.append({'expert_id':eid,'error':'Unknown expert ID'}); continue
        if eid in proposed: duplicate_ids.add(eid)
        proposed[eid] = row
    output = []
    for expert in experts:
        eid = expert['id']; row = proposed.get(eid)
        item = dict(deepcopy(expert), support=0.0, refutation=0.0,
            rank_score=0.0, matches=[], usable_links=0,
            semantic_entailment_independently_verified=False)
        if row is None or eid in duplicate_ids:
            errors.append({'expert_id':eid,'error':'Missing or duplicate candidate result'})
            item.update(status='MATCHING_ERROR',reason='Missing or duplicate candidate result')
            output.append(item); continue
        item['reason'] = row.get('reason','')
        seen = set()
        for link in row.get('matches',[]):
            m = deepcopy(link); cid = m.get('check_id'); direction = m.get('check_direction')
            identity = (cid,direction)
            if (cid not in check_by_id or direction not in {'SUPPORT','REFUTE'}
                    or m.get('relation') not in RELATIONS
                    or type(m.get('same_object')) is not bool
                    or type(m.get('conclusion_aligned')) is not bool
                    or not isinstance(m.get('missing_conditions'),list)):
                errors.append({'expert_id':eid,'check_id':cid,'error':'Invalid match schema'})
                continue
            if identity in seen:
                errors.append({'expert_id':eid,'check_id':cid,'error':'Duplicate match ignored'})
                continue
            seen.add(identity)
            c = check_by_id[cid]
            m.update(check_label=c['label'], check_statement=c['hypotheses'][direction],
                check_score=c['scores'][direction], support_contribution=0.0,
                refutation_contribution=0.0, admitted=False)
            admitted = (m['same_object'] and m['conclusion_aligned']
                and not m['missing_conditions'] and m['relation'] in {
                    'EQUIVALENT','CHECK_IMPLIES_EXPERT','CHECK_CONTRADICTS_EXPERT'})
            if admitted:
                item['usable_links'] += 1; m['admitted'] = True
                if m['relation'] == 'CHECK_CONTRADICTS_EXPERT':
                    m['refutation_contribution'] = m['check_score']
                    item['refutation'] = max(item['refutation'],m['check_score'])
                else:
                    m['support_contribution'] = m['check_score']
                    item['support'] = max(item['support'],m['check_score'])
            item['matches'].append(m)
        item['rank_score'] = item['support']-item['refutation']
        if item['support'] and item['refutation']: item['status'] = 'CONFLICT'
        elif item['support']: item['status'] = 'SUPPORTED'
        elif item['refutation']: item['status'] = 'COUNTERSUPPORTED'
        else: item['status'] = 'NO_USABLE_SUPPORT'
        output.append(item)
    # Exactly unchanged on zero evidence and tied scores; never use trial results.
    output.sort(key=lambda x:(not x.get('ranking_eligible',True),-x['rank_score'],x['old_rank']))
    rank=0
    for row in output:
        if row.get('ranking_eligible',True):
            rank+=1;row['new_rank']=rank
        else:row['new_rank']=None
    return {'ranked_experts':output,'validation_errors':errors,
        'coverage':{'expected':len(experts),'retained':len(output),
                    'matching_errors':sum(r['status']=='MATCHING_ERROR' for r in output)},
        'scoring_rule':'support=max admitted supporting check score; refutation=max admitted contradicting score; rank=support-refutation; ties keep old order',
        'no_match_is_not_refutation':True,'repair_outcomes_read':False}
