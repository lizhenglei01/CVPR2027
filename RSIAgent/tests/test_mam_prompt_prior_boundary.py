"""Runtime role prompts must not supply the T020 distinctions being evaluated."""
from unittest.mock import Mock

from core.verifier_runtime import agentic_verifier_system_for
from mam.adapters import MemoryAdapter, ModelAdapter
from mam.budget import BudgetController
from mam.debug_comparison import current_router_prompt
from mam.types import MAMConfig


def test_verifier_and_learning_prompts_do_not_preteach_task_solution():
    attribution = {
        'attribution_result': 'An observed operation contradicted an original requirement.',
        'source_basis': ['An original observation.'],
        'attribution_status': 'SUPPORTED',
    }
    model = ModelAdapter('unused', Mock(), BudgetController(MAMConfig()))
    model.json = Mock(side_effect=[attribution, {'layer': 'memory', 'confidence': .9,
                                              'prediction': 'Test the corrected premise.'}])
    model.route_attribution(current_router_prompt(), {'instruction': 'A new task.', 'events': []})
    prompts = [agentic_verifier_system_for(mode, allow_unverified=True)
               for mode in ['effect_isolated', 'rollback_mirror']]
    prompts += [call.args[0] for call in model.json.call_args_list]

    memory_model = Mock()
    memory_model.json.return_value = {
        'status': 'insufficient_knowledge_evidence', 'reason': 'No reusable gap established.'}
    try:
        MemoryAdapter(memory_model).revise('A new task.', {}, [], None)
    except ValueError:
        pass
    prompts.append(memory_model.json.call_args.args[0])
    attribution_prompt = model.json.call_args_list[0].args[0]
    assert 'Build a compact item-by-item comparison' in attribution_prompt
    assert 'what was preserved, omitted, added, or otherwise transformed' in attribution_prompt
    assert 'A difference alone does not prove an error or its effect' in attribution_prompt
    assert 'Return parallel_item_reviews' in attribution_prompt
    assert 'unexplained_difference' in attribution_prompt
    assert 'A justified existing treatment does not by itself refute a simpler alternative' in attribution_prompt
    assert 'what information must be preserved' in attribution_prompt
    assert 'Do not force a difference or a simplification candidate' in attribution_prompt
    assert 'check reading burden as well as semantic accuracy' in attribution_prompt
    assert 'display duration, text length, line count' in attribution_prompt
    assert 'Do not invent measurements or a universal length limit' in attribution_prompt
    assert 'a concrete simpler replacement may remain an UNRESOLVED candidate' in attribution_prompt
    assert 'State the actual replacement text and preserve key facts' in attribution_prompt
    assert 'numbers, negation, and necessary conditions' in attribution_prompt
    assert 'Respect explicit verbatim or completeness requirements' in attribution_prompt
    assert 'Do not infer correctness or a scoring benefit from brevity alone' in attribution_prompt
    assert 'one UNRESOLVED candidate per proposed value' in attribution_prompt
    assert 'materially different answer categories' in attribution_prompt
    assert 'The proposed value is a trial assumption' in attribution_prompt
    assert 'score gain as proof' in attribution_prompt
    assert 'distinguish observed facts from the decision rule' in attribution_prompt
    assert 'computed pass/fail flag' in attribution_prompt
    assert 'the EXACT requested property' in attribution_prompt
    assert 'Holding the observations fixed' in attribution_prompt
    assert 'Do not silently omit it by grouping it among supported failures' in attribution_prompt
    assert 'criterion_reviews' in attribution_prompt
    from mam.attribution import CRITERION_EVIDENCE_PROMPT
    assert all(term not in CRITERION_EVIDENCE_PROMPT for term in (
        'T029', 'QA_CHECKLIST', '320px', 'equalRowEdges', 'grid', 'overflow', '[f]', '[p]'))
    from mam.attribution import TRIAL_PRIORITY_PROMPT
    assert 'break ties by how directly the observations address the EXACT requested property' in TRIAL_PRIORITY_PROMPT
    assert 'Return evidence_link inside trial_priority' in TRIAL_PRIORITY_PROMPT
    assert all(term not in TRIAL_PRIORITY_PROMPT for term in (
        'T029', 'QA_CHECKLIST', '320px', 'equalRowEdges',
        'grid_alignment', 'about_categories', '0.9697'))
    assert 'That temperature' not in attribution_prompt
    assert 'Chiikawa' not in attribution_prompt
    forbidden = (
        'For recurring services', 'six monthly', 'six billing', 'prepayment',
        'prepaid', 'billing cadence', 'duration of contractual commitment',
        'rendering code explains a conflicting third-party label',
        'BudgetWise', 'First Responder Savings',
    )
    for prompt in prompts:
        assert all(fragment.casefold() not in prompt.casefold() for fragment in forbidden)
