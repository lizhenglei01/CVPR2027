import hashlib
from collections import deque

from mam.progress import program_identity
from mam.repair_evidence import repair_candidate


class OnlineMonitor:
    """Mechanical triggers, not a third task-success judge."""

    def __init__(self, config):
        self.config = config
        self.failures = 0
        self.signatures = deque(maxlen=config.repeat_threshold)
        self.last_observation = None
        self.wrong_seen = False
        self.repair_candidates = []
        self.counted_repairs = set()

    def observe(self, event, progress=None):
        kind = event["kind"]
        if kind == "program":
            if event.get("infra_fail"):
                self.signatures.clear()
                return ""
            if event.get("observed_file_change"):
                # A repeated command may legitimately update a file each time.
                self.signatures.clear()
            if self.wrong_seen and repair_candidate(event):
                self.repair_candidates.append(program_identity(event.get("code", "")))
            signature = hashlib.sha256((event["code"] + "\0" + event["stdout"])
                                       .encode()).hexdigest()
            if not event.get("observed_file_change"):
                self.signatures.append(signature)
            if (len(self.signatures) == self.config.repeat_threshold
                    and len(set(self.signatures)) == 1):
                self.signatures.clear()
                return "repeated_program_and_result"
        elif kind == "look":
            images = event.get("images") or event.get("image_paths") or []
            if isinstance(images, bytes):
                images = [images]
            observation = (str(event.get("observation") or ""),
                           tuple(hashlib.sha256(item).hexdigest()
                                 if isinstance(item, bytes) else str(item)
                                 for item in images))
            if observation != self.last_observation:
                # A fresh observation may show progress even if a command repeats.
                self.signatures.clear()
            self.last_observation = observation
        elif kind == "verification":
            if self.config.trigger_policy in {'goal', 'event'}:
                # Goal policy never combines wrong with unverified globally.
                self.failures = 0
                if progress and progress.get('goal_ids'):
                    return 'goal_specific_semantic_stagnation'
                if (self.config.trigger_policy == 'event' and progress
                        and progress.get('fallback_diagnosis')):
                    return 'recorded_wrong_with_new_actions_mapping_unavailable'
                return ''
            if event["verdict"] == "wrong":
                if not self.wrong_seen:
                    self.wrong_seen = True
                    self.repair_candidates.clear()
                    return ""
                distinct = [item for item in self.repair_candidates
                            if item not in self.counted_repairs]
                self.repair_candidates.clear()
                if not distinct:
                    return ""
                self.counted_repairs.add(distinct[0])
                self.failures += 1
                if self.failures >= self.config.failure_threshold:
                    self.failures = 0
                    return "repeated_verification_failure"
            elif event["verdict"] == "unverified":
                # An uncertain result requests evidence; it is not a failed repair.
                self.failures = 0
                self.wrong_seen = False
                self.repair_candidates.clear()
                self.counted_repairs.clear()
            elif event["verdict"] == "pass":
                self.failures = 0
                self.wrong_seen = False
                self.repair_candidates.clear()
                self.counted_repairs.clear()
        elif kind == "attempt_end" and event.get("status") == "stalled":
            return "actor_stalled"
        return ""
