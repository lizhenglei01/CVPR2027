"""Carry original Actor-visible observations separately from reusable knowledge.

The caller must supply original task observations, not scorer output or private
audit records. Field filtering is a transport boundary, not a content sandbox.
Historical programs are evidence of actions; they are never executed here.
"""
from copy import deepcopy

from mam.attribution import source_only_attribution_input


ACTOR_EVIDENCE_HANDOFF_GUIDANCE = (
    'Read historical_evidence.json before deciding that attribution details are '
    'unavailable. It contains original visible observations and historical code, '
    'not verified answers. Map referenced counts, measurements, locations and '
    'intermediate results back to the current source and saved target. Historical '
    'paths may refer to files that were not archived; the packet does not restore '
    'their contents or image bytes. Inspect available public inputs and reconstruct '
    'a bounded method when possible; do not treat an absent intermediate as present, '
    'execute historical code blindly, or reach outside the authorized workspace. '
    'Record what could be mapped, reproduced, contradicted or remains missing. '
)


def actor_evidence_packet(instruction, actor_visible_events):
    """Preserve full observations/code without host paths, scores or judgments."""
    if not isinstance(actor_visible_events, list) or not all(
            isinstance(event, dict) for event in actor_visible_events):
        raise ValueError('Expected a list of original Actor-visible event objects')
    source = source_only_attribution_input({
        'instruction': instruction, 'events': deepcopy(actor_visible_events)})
    return {
        'schema_version': 1,
        'instruction': instruction,
        'events': source['events'],
        'evidence_boundary': source['evidence_boundary'],
        'historical_artifact_contents_restored': False,
        'interpretation': 'Historical model predictions and actions are unverified leads.',
    }
