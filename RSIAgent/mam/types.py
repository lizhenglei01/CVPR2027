from dataclasses import dataclass, field


@dataclass
class MAMConfig:
    repeat_threshold: int = 3
    failure_threshold: int = 2
    max_evolutions: int = 3  # Per identified hypothesis, including generation revisions.
    min_actor_remaining: int = 10
    evidence_window: int = 12
    evidence_chars: int = 6000
    min_confidence: float = 0.7
    model: str = ""
    mmg2skill_root: str = ""
    harvest_root: str = ""
    memory_enabled: bool = True
    memory_candidate_path: str = ""
    memory_library_roots: list[str] = field(default_factory=list)
    skill_enabled: bool = True
    skill_execution_efficiency_enabled: bool = False
    skill_tool_roots: list[str] = field(default_factory=list)
    evolution_enabled: bool = True
    trigger_policy: str = "legacy"
    progress_parse_reports: bool = False
    goal_failed_attempts: int = 2
    max_unknown_rechecks: int = 2  # Deprecated compatibility field; no task-control effect.
    diagnosis_cooldown_iters: int = 20
    seed_library_enabled: bool = False
    seed_review_required: bool = True
    seed_roots: list[str] = field(default_factory=list)
    seed_top_k: int = 5
    seed_min_score: float = 0.12
    promote_enabled: bool = False
    promote_root: str = ""
    promote_after_behavior_confirmation: bool = True
    field_evidence_check_enabled: bool = False
    evidence_aware_verifier: bool = False
    post_score_diagnosis_enabled: bool = True
    post_score_threshold: float = 1.0
    post_score_candidate_direct_score: bool = False  # Isolated candidate experiments only.
    # Opt-in analyzer only; legacy keeps its original prompts and routing.
    attribution_mode: str = "legacy"
    attribution_expert_timeout: int = 600
    attribution_compatibility_expert_enabled: bool = False

    @classmethod
    def load(cls, path=None):
        import json
        from pathlib import Path
        values = json.loads(Path(path).read_text()) if path else {}
        # Historical parser and MAM inference caps no longer control calls.
        values.pop('max_progress_calls', None)
        values.pop('max_llm_calls', None)
        result = cls(**values)
        if (not isinstance(result.memory_library_roots, list)
                or not all(isinstance(root, str) and root.strip()
                           for root in result.memory_library_roots)):
            raise ValueError('memory_library_roots must be a list of non-empty strings')
        base = Path(path).expanduser().resolve().parent if path else Path.cwd()
        result.memory_library_roots = [str((base / Path(root).expanduser()).resolve())
                                       for root in result.memory_library_roots]
        if (not isinstance(result.skill_tool_roots, list)
                or not all(isinstance(root, str) and root.strip()
                           for root in result.skill_tool_roots)):
            raise ValueError('skill_tool_roots must be a list of non-empty strings')
        result.skill_tool_roots = [str((base / Path(root).expanduser()).resolve())
                                   for root in result.skill_tool_roots]
        if not isinstance(result.memory_candidate_path, str):
            raise ValueError('memory_candidate_path must be a string')
        if result.memory_candidate_path:
            candidate = Path(result.memory_candidate_path).expanduser().resolve(strict=True)
            if not candidate.is_file():
                raise ValueError('memory_candidate_path must name a file')
            result.memory_candidate_path = str(candidate)
        for name in ("repeat_threshold", "failure_threshold", "max_evolutions",
                     "min_actor_remaining", "evidence_window", "evidence_chars",
                     "goal_failed_attempts", "max_unknown_rechecks",
                     "diagnosis_cooldown_iters"):
            if type(getattr(result, name)) is not int or getattr(result, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(result.seed_library_enabled) is not bool:
            raise ValueError("seed_library_enabled must be boolean")
        if type(result.seed_review_required) is not bool:
            raise ValueError("seed_review_required must be boolean")
        if not isinstance(result.seed_roots, list) or not all(
                isinstance(root, str) and root.strip() for root in result.seed_roots):
            raise ValueError("seed_roots must be a list of non-empty strings")
        if type(result.seed_top_k) is not int or result.seed_top_k < 1:
            raise ValueError("seed_top_k must be a positive integer")
        if not 0 <= result.seed_min_score <= 1:
            raise ValueError("seed_min_score must be between zero and one")
        if type(result.promote_enabled) is not bool:
            raise ValueError("promote_enabled must be boolean")
        if type(result.promote_after_behavior_confirmation) is not bool:
            raise ValueError("promote_after_behavior_confirmation must be boolean")
        if not isinstance(result.promote_root, str):
            raise ValueError("promote_root must be a string")
        if result.promote_enabled and not result.promote_root.strip():
            raise ValueError("promote_root is required when promotion is enabled")
        if not 0 <= result.min_confidence <= 1:
            raise ValueError("min_confidence must be between zero and one")
        if (type(result.post_score_threshold) not in (int, float)
                or not 0 <= result.post_score_threshold <= 1):
            raise ValueError('post_score_threshold must be between zero and one')
        if result.evidence_window > 20:
            raise ValueError("V1 evidence_window must fit one MMG analysis chunk (<=20)")
        if result.trigger_policy not in {'legacy', 'goal', 'event'}:
            raise ValueError('Unknown trigger_policy')
        for name in ('memory_enabled', 'skill_enabled', 'evolution_enabled',
                     'skill_execution_efficiency_enabled',
                     'progress_parse_reports', 'field_evidence_check_enabled',
                     'evidence_aware_verifier', 'post_score_diagnosis_enabled'):
            if type(getattr(result, name)) is not bool:
                raise ValueError(name + ' must be boolean')
        if type(result.post_score_candidate_direct_score) is not bool:
            raise ValueError('post_score_candidate_direct_score must be boolean')
        if result.attribution_mode not in {
                'legacy', 'compact_single', 'parallel_experts', 'cognition_first'}:
            raise ValueError('Unknown attribution_mode')
        if type(result.attribution_expert_timeout) is not int or result.attribution_expert_timeout < 1:
            raise ValueError('attribution_expert_timeout must be a positive integer')
        if type(result.attribution_compatibility_expert_enabled) is not bool:
            raise ValueError('attribution_compatibility_expert_enabled must be boolean')
        if (result.attribution_compatibility_expert_enabled
                and result.attribution_mode not in ('parallel_experts', 'cognition_first')):
            raise ValueError('The compatibility expert requires parallel_experts mode')
        return result


@dataclass(frozen=True)
class Decision:
    action: str = "CONTINUE"
    reason: str = ""
    feedback: str = ""

    def as_dict(self):
        return {"action": self.action, "reason": self.reason, "feedback": self.feedback}


@dataclass
class Diagnosis:
    layer: str
    confidence: float
    reason: str
    evidence: list[str] = field(default_factory=list)
    prediction: str = ""
    actor_feedback: str = ""
    reusable_layer: str = ""
    reusable_hypothesis: str = ""
    supporting_report_iters: list[int] = field(default_factory=list)
    same_unresolved_claim: bool = False
    supplement_addresses_claim: bool = False
    attribution_result: str = ""
    classified_attributions: list[dict] = field(default_factory=list)
    attribution: dict = field(default_factory=dict)
    candidate_trial: bool = False
    trial_route: str = ""
    direct_edit_plan: dict = field(default_factory=dict)
    actor_action_plan: dict = field(default_factory=dict)
    precondition_scope: str = "unknown"
    trial_effect_probe: dict = field(default_factory=dict)
    selected_hypothesis: dict = field(default_factory=dict)
    hypothesis_queue: list[dict] = field(default_factory=list)
