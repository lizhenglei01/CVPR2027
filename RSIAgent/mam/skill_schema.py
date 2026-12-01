"""Normalize MMG skill bodies without inventing missing procedures."""

from dataclasses import asdict, dataclass
import json
import re


class SkillFormatError(ValueError):
    def __init__(self, name, missing):
        self.name, self.missing = name, missing
        super().__init__(f"Skill {name!r} has missing or invalid fields: {', '.join(missing)}")


ALIASES = {
    'applicability': ('applicability', 'when to use', 'scope', 'use cases'),
    'preconditions': ('precondition', 'preconditions', 'prerequisites', 'requirements'),
    'procedure': ('procedure', 'steps', 'workflow', 'instructions'),
    'validation': ('validation', 'verification', 'success criteria', 'checks'),
}


@dataclass(frozen=True)
class SkillSchema:
    skill_name: str
    applicability: str
    preconditions: list[str]
    procedure: list[str]
    validation: list[str]
    evidence_refs: list[str]

    def to_dict(self):
        return asdict(self)

    def markdown(self):
        parts = ['## Applicability\n' + self.applicability]
        for title, field in (('Preconditions', 'preconditions'), ('Procedure', 'procedure'),
                             ('Validation', 'validation'), ('Evidence References', 'evidence_refs')):
            parts.append('## ' + title + '\n' + '\n'.join(
                f'{i}. {value}' for i, value in enumerate(getattr(self, field), 1)))
        return '\n\n'.join(parts) + '\n'


def _items(value):
    if isinstance(value, str):
        value = [re.sub(r'^\s*(?:[-*+]\s+|\d+[.)]\s+)', '', line).strip()
                 for line in value.splitlines() if line.strip()]
    if not isinstance(value, list) or not value or not all(
            isinstance(item, str) and len(item.strip()) >= 8 for item in value):
        return []
    return [item.strip() for item in value]


def from_fields(fields, evidence_refs):
    name = fields.get('skill_name')
    missing = []
    if not isinstance(name, str) or not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', name):
        missing.append('skill_name')
    applicability = fields.get('applicability')
    if not isinstance(applicability, str) or len(applicability.strip()) < 8:
        missing.append('applicability')
    lists = {key: _items(fields.get(key)) for key in ('preconditions', 'procedure', 'validation')}
    missing.extend(key for key, value in lists.items() if not value)
    refs = _items(evidence_refs)
    if not refs:
        missing.append('evidence_refs')
    if missing:
        raise SkillFormatError(str(name), missing)
    return SkillSchema(name, applicability.strip(), **lists, evidence_refs=refs)


def normalize_skill(skill, evidence_refs):
    headings = list(re.finditer(r'^(#{2,6})\s+(.+?)\s*#*\s*$', skill.content, re.MULTILINE))
    fields = {'skill_name': skill.name, 'applicability': skill.description}
    sections = {}
    ancestors = []
    for i, heading in enumerate(headings):
        level = len(heading.group(1))
        title = heading.group(2).strip().lower()
        field = next((key for key, aliases in ALIASES.items() if title in aliases), None)
        # MMG may emit an empty "Steps" wrapper containing two explicit sibling
        # sections. Treat only that shape as a container; genuine procedure text
        # with validation nested inside it remains invalid.
        if title == 'steps' and i + 1 < len(headings):
            descendants = []
            for following in headings[i + 1:]:
                if len(following.group(1)) <= level:
                    break
                descendants.append(following)
            children = [h for h in descendants if len(h.group(1)) == level + 1]
            if (len(children) == 2
                    and [h.group(2).strip().lower() for h in children]
                    == ['procedure', 'validation']
                    and not skill.content[heading.end():children[0].start()].strip()):
                field = None
        while ancestors and ancestors[-1][0] >= level:
            ancestors.pop()
        parent = next((key for _, key in reversed(ancestors) if key), None)
        ancestors.append((level, field))
        if not field:
            continue
        if parent:
            # An alias nested in its own section is a label, not a second field.
            if parent != field:
                raise SkillFormatError(skill.name, [field + ' (nested under ' + parent + ')'])
            continue
        if field in sections:
            raise SkillFormatError(skill.name, [field + ' (duplicate section)'])
        end = next((following.start() for following in headings[i + 1:]
                    if len(following.group(1)) <= level), len(skill.content))
        body = skill.content[heading.end():end]
        value = re.sub(r'^#{2,6}\s+.+$', '', body, flags=re.MULTILINE).strip()
        sections[field] = value
    fields.update(sections)
    return from_fields(fields, evidence_refs)


def json_to_markdown(response, evidence_refs):
    """Adapt explicit JSON fields to MMG's native Markdown parser."""
    text = response.strip()
    if text.startswith('```json') and text.endswith('```'):
        text = text[7:-3].strip()
    if not text.startswith(('{', '[')):
        return response
    data = json.loads(text)
    rows = data.get('skills', [data]) if isinstance(data, dict) else data
    if not isinstance(rows, list) or not rows:
        raise SkillFormatError('response', ['skills'])
    result = []
    for row in rows:
        if not isinstance(row, dict):
            raise SkillFormatError('response', ['skill object'])
        fields = {'skill_name': row.get('skill_name', row.get('name'))}
        for field, aliases in ALIASES.items():
            keys = (field,) + tuple(alias.replace(' ', '_') for alias in aliases)
            fields[field] = next((row[key] for key in keys if key in row), None)
        schema = from_fields(fields, evidence_refs)
        result.append('# ' + schema.skill_name + '\n> ' + schema.applicability + '\n\n'
                      + schema.markdown())
    return '\n---\n\n'.join(result)
