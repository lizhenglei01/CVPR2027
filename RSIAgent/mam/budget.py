import time
from core.run_budget import current_budget


class BudgetController:
    """Account for MAM calls using the original task budget, without a call cap."""
    def __init__(self, config):
        self.config = config
        self.calls = 0
        self.diagnoses = 0
        self.completed_diagnoses = 0
        self.evolutions = 0
        self.candidate_evolutions = {}
        self.candidates_generated = 0
        self.candidates_accepted = 0
        self.candidate_activations = 0
        self.candidate_context_deliveries = 0
        self.behavior_confirmations = 0
        self.initial_memory_reuses = 0
        self.initial_memory_deliveries = {'actor': 0, 'verifier': 0}
        self.started = time.monotonic()
        self.records = []
        self.verification_seconds = 0.0
        self.diagnosis_seconds = 0.0
        self.evolution_seconds = 0.0
        self.turns_by_role = {}

    def record_turn(self, role):
        self.turns_by_role[role] = self.turns_by_role.get(role, 0) + 1

    def can_diagnose(self, remaining, required_calls=1):
        active = current_budget()
        role_remaining = (active.rounds - active.turns
                          if active and active.rounds is not None else float("inf"))
        return (remaining >= self.config.min_actor_remaining
                and role_remaining >= required_calls + self.config.min_actor_remaining)

    def can_evolve(self, remaining, required_calls=3, *, candidate_id=None):
        # Identified hypotheses have independent generation/revision allowances.
        # Keep the aggregate counter for cost accounting and unique work paths,
        # and the historical limit for legacy diagnoses without a hypothesis ID.
        attempts = (self.candidate_evolutions.get(candidate_id, 0)
                    if candidate_id is not None else self.evolutions)
        return (attempts < self.config.max_evolutions
                and self.can_diagnose(remaining, required_calls))

    def charge_evolution(self, *, candidate_id=None):
        self.evolutions += 1
        if candidate_id is not None:
            self.candidate_evolutions[candidate_id] = (
                self.candidate_evolutions.get(candidate_id, 0) + 1)

    def charge_call(self):
        active = current_budget()
        if active:
            active.check()
        self.calls += 1
        if active:
            active.turns += 1

    def record(self, record):
        self.records.append(record)

    def summary(self):
        known = [r for r in self.records if r["input_tokens"] is not None
                 and r["output_tokens"] is not None]
        roles = {}
        for record in self.records:
            aggregate = roles.setdefault(record['role'], dict(requests=0, known_input_tokens=0,
                known_output_tokens=0, unknown_usage_requests=0, seconds=0.0))
            aggregate['requests'] += 1
            aggregate['seconds'] += record['seconds']
            if record['input_tokens'] is None or record['output_tokens'] is None:
                aggregate['unknown_usage_requests'] += 1
            else:
                aggregate['known_input_tokens'] += record['input_tokens']
                aggregate['known_output_tokens'] += record['output_tokens']
        active = current_budget()
        return {"mam_llm_calls": self.calls,
                "diagnosis_attempts": self.diagnoses,
                "diagnoses_completed": self.completed_diagnoses,
                "evolution_attempts": self.evolutions,
                "candidate_evolution_attempts": dict(self.candidate_evolutions),
                "candidates_generated": self.candidates_generated,
                "candidates_gate_accepted": self.candidates_accepted,
                "candidate_activations": self.candidate_activations,
                "candidate_context_deliveries": self.candidate_context_deliveries,
                "behavior_confirmations": self.behavior_confirmations,
                "initial_memory_reuses": self.initial_memory_reuses,
                "initial_memory_context_deliveries": dict(self.initial_memory_deliveries),
                "semantic_component_use_proven": False,
                "shared_role_rounds_consumed": active.turns if active else None,
                "request_usage_by_role": roles,
                "completed_turns_by_role": self.turns_by_role,
                "transport_requests": len(self.records),
                "transport_errors": sum(r["status"] == "error" for r in self.records),
                "known_input_tokens": sum(r["input_tokens"] for r in known),
                "known_output_tokens": sum(r["output_tokens"] for r in known),
                "token_usage_unknown_requests": len(self.records) - len(known),
                "token_usage_complete": len(known) == len(self.records),
                "verification_seconds": self.verification_seconds,
                "diagnosis_seconds": self.diagnosis_seconds,
                "evolution_seconds": self.evolution_seconds,
                "elapsed_seconds": time.monotonic() - self.started,
                "gui_operations": None,
                "gui_operations_note": "Arbitrary Python/Bash programs are not primitive GUI steps",
                "online_evaluator_calls": 0}
