"""Read-only retrieval and applicability review for external GUI Skills."""

from dataclasses import dataclass, asdict
import hashlib
import re
from pathlib import Path


_TOKEN_RE = re.compile(r"[\w']+", re.UNICODE)
_STOPWORDS = {
    "the", "a", "an", "to", "of", "in", "on", "for", "and", "or",
    "is", "be", "with", "by", "at", "from", "as", "this", "that",
    "task", "user", "please", "use", "do", "make", "将", "把", "请", "的",
}


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in _TOKEN_RE.findall(text or "")
            if len(token) >= 2 and token.lower() not in _STOPWORDS}


def _frontmatter(text: str) -> tuple[str, str, str]:
    if not re.match(r"^\s*---\s*$", text.splitlines()[0] if text.splitlines() else ""):
        return "", "", ""
    lines = text.splitlines()
    end_line = next((i for i, line in enumerate(lines[1:], 1)
                     if re.match(r"^\s*---\s*$", line)), None)
    if end_line is None:
        return "", "", ""
    name = ""
    description = ""
    domain = ""
    for i, line in enumerate(lines[1:end_line], 1):
        key, separator, value = line.partition(":")
        if not separator:
            continue
        if key.strip() == "name":
            name = value.strip().strip("'\"")
        elif key.strip() == "description":
            description = value.strip().strip("'\"")
            if description in {">", ">-", ">+", "|", "|-", "|+"}:
                # Some published packages use uneven YAML indentation. Read
                # their explicit description block without rewriting the source.
                continuation = []
                for following in lines[i + 1:end_line]:
                    if re.match(r"^\s*[A-Za-z_][\w-]*\s*:", following):
                        break
                    if following.strip():
                        continuation.append(following.strip())
                description = " ".join(continuation)
        elif key.strip() in {"domain", "application", "app"}:
            domain = value.strip().strip("'\"")
    return name, description, domain


@dataclass(frozen=True)
class SeedSkill:
    source: str
    path: str
    name: str
    application: str
    description: str
    text: str
    score: float
    sha256: str

    def metadata(self) -> dict:
        value = asdict(self)
        value.pop("text", None)
        return value


class SeedSkillRetriever:
    """Small deterministic retriever; source files are never modified."""

    def __init__(self, roots=(), min_score=0.12, top_k=5):
        self.roots = tuple(Path(root).expanduser().resolve() for root in roots)
        self.min_score = float(min_score)
        self.top_k = int(top_k)

    def _paths(self):
        seen = set()
        for root in self.roots:
            if not root.is_dir():
                continue
            paths = list(root.rglob("SKILL.md"))
            # Skill-Evo4GUI publishes its three examples as top-level .md
            # packages instead of the MMSkills SKILL.md layout.
            if root.name == "skills":
                paths.extend(root.glob("*.md"))
            for path in sorted(paths):
                path = path.resolve()
                if path.name.lower() == "readme.md":
                    continue
                # MMSkills ships one domain-level routing guide at
                # ubuntu/multi_apps/SKILL.md; it is not a runnable workflow.
                if (path in seen or
                        (path.name == "SKILL.md" and path.parent == root) or
                        (path.parent.parent == root and path.parent.name == "multi_apps")):
                    continue
                seen.add(path)
                yield path

    def index(self) -> list[SeedSkill]:
        result = []
        for path in self._paths():
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            name, description, declared_application = _frontmatter(text)
            name = name or (path.parent.name if path.name == "SKILL.md" else path.stem)
            parts = path.parts
            if declared_application:
                application = declared_application
            elif "a-evolve" in parts:
                application = "osworld"
            else:
                application = next((parts[i + 1] for i, part in enumerate(parts[:-1])
                                    if part in {"ubuntu", "osworld"} and i + 1 < len(parts)),
                                   path.parent.parent.name)
            source = "MMSkills" if "MMSkills" in parts else (
                "A-Evolve" if "a-evolve" in parts else "Skill-Evo4GUI")
            result.append(SeedSkill(source, str(path), name, application,
                                    description, text,
                                    0.0, hashlib.sha256(text.encode()).hexdigest()))
        return result

    def retrieve(self, instruction: str) -> list[SeedSkill]:
        query = _tokens(instruction)
        ranked = []
        for skill in self.index():
            searchable = _tokens(" ".join((skill.name, skill.application,
                                             skill.description, skill.text[:6000])))
            overlap = query & searchable
            if not overlap:
                continue
            score = len(overlap) / max(1, len(query))
            if skill.application.lower() in (instruction or "").lower():
                score += 0.15
            ranked.append(SeedSkill(skill.source, skill.path, skill.name,
                                    skill.application, skill.description, skill.text,
                                    min(1.0, score), skill.sha256))
        ranked.sort(key=lambda item: (-item.score, item.source, item.name))
        return [item for item in ranked[:self.top_k] if item.score >= self.min_score]

    @staticmethod
    def serialize_candidates(candidates: list[SeedSkill], *, include_text=False) -> list[dict]:
        return [item.metadata() | ({'text': item.text} if include_text else {})
                for item in candidates]
