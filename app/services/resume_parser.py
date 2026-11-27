from functools import lru_cache
import json
from pathlib import Path
import re

import fitz  # PyMuPDF

from app.schemas.candidate import (
    EducationItem,
    ExperienceItem,
    ParsedResumeResponse,
    ProjectItem,
)

TAXONOMY_PATH = Path(__file__).resolve().parents[2] / "data" / "taxonomy" / "skills.json"

EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
YEAR_PATTERN = re.compile(r"\b(19\d{2}|20\d{2})(?:\s*[-–—]\s*(?:19\d{2}|20\d{2}|Present|Current))?\b", re.IGNORECASE)
DEGREE_PATTERN = re.compile(
    r"\b(B\.?Tech|B\.?E\.?|B\.?S\.?|B\.?Sc|M\.?Tech|M\.?S\.?|M\.?Sc|MBA|Ph\.?D|Bachelor|Master)\b",
    re.IGNORECASE,
)

SECTION_HEADERS: dict[str, list[str]] = {
    "skills": ["skills", "technical skills", "core competencies", "technologies", "tech stack"],
    "education": ["education", "academic background", "academics"],
    "experience": ["experience", "work experience", "professional experience", "internships", "employment"],
    "projects": ["projects", "personal projects", "academic projects", "key projects"],
}


class ResumeParseError(ValueError):
    pass


@lru_cache
def _load_compiled_skill_patterns() -> list[tuple[str, list[re.Pattern[str]]]]:
    with TAXONOMY_PATH.open("r", encoding="utf-8") as fh:
        raw_taxonomy: dict[str, list[str]] = json.load(fh)

    compiled: list[tuple[str, list[re.Pattern[str]]]] = []
    for canonical_name, aliases in raw_taxonomy.items():
        patterns: list[re.Pattern[str]] = []
        for alias in aliases:
            escaped = re.escape(alias)
            # Single-character tokens like "C" require exact case to reduce false positives.
            flags = 0 if len(alias) == 1 else re.IGNORECASE
            pattern = re.compile(rf"(?<![A-Za-z0-9_+#.]){escaped}(?![A-Za-z0-9_+#])", flags)
            patterns.append(pattern)
        compiled.append((canonical_name, patterns))
    return compiled


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    if not pdf_bytes:
        raise ResumeParseError("Uploaded PDF file is empty")
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            pages = [page.get_text("text") for page in doc]
    except Exception as exc:
        raise ResumeParseError("Could not read PDF file; ensure it is a valid PDF") from exc

    text = "\n".join(pages).strip()
    if not text:
        raise ResumeParseError("No extractable text found in PDF (scanned image PDFs are not supported yet)")
    return text


def extract_skills(text: str) -> list[str]:
    found: list[str] = []
    for canonical_name, patterns in _load_compiled_skill_patterns():
        if any(pattern.search(text) for pattern in patterns):
            found.append(canonical_name)
    return sorted(found)


def _match_section_header(line: str) -> str | None:
    cleaned = re.sub(r"[:|\-_=]+$", "", line.strip()).strip().lower()
    if not cleaned or len(cleaned) > 40:
        return None
    for section, keywords in SECTION_HEADERS.items():
        if cleaned in keywords:
            return section
    return None


def _split_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {
        "header": [],
        "skills": [],
        "education": [],
        "experience": [],
        "projects": [],
    }
    current = "header"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        matched = _match_section_header(line)
        if matched:
            current = matched
            continue
        sections[current].append(line)
    return sections


def _extract_name(header_lines: list[str], email: str | None) -> str | None:
    for line in header_lines[:5]:
        if email and email in line:
            continue
        if any(char.isdigit() for char in line) or "http" in line.lower() or "linkedin" in line.lower():
            continue
        words = line.split()
        if 1 <= len(words) <= 5:
            return line
    return None


def _parse_education(lines: list[str]) -> list[EducationItem]:
    if not lines:
        return []
    items: list[EducationItem] = []
    current: EducationItem | None = None

    for line in lines:
        year_match = YEAR_PATTERN.search(line)
        degree_match = DEGREE_PATTERN.search(line)
        is_bullet = line.startswith(("-", "*", "•"))

        if not is_bullet and (current is None or degree_match or (year_match and current.year)):
            if current is not None:
                items.append(current)
            parts = [p.strip() for p in re.split(r"\s*[|—–-]\s*", line) if p.strip()]
            institution = parts[0] if parts else line
            degree = parts[1] if len(parts) > 1 else (degree_match.group(0) if degree_match else "")
            current = EducationItem(
                institution=institution,
                degree=degree,
                year=year_match.group(0) if year_match else None,
            )
        elif current is not None:
            if not current.degree and degree_match:
                current.degree = line
            elif not current.year and year_match:
                current.year = year_match.group(0)
            else:
                current.details = f"{current.details}; {line}".lstrip("; ") if current.details else line

    if current is not None:
        items.append(current)
    return items


def _parse_experience(lines: list[str]) -> list[ExperienceItem]:
    if not lines:
        return []
    items: list[ExperienceItem] = []
    current: ExperienceItem | None = None

    for line in lines:
        is_bullet = line.startswith(("-", "*", "•"))
        cleaned = line.lstrip("-*• ").strip()
        year_match = YEAR_PATTERN.search(cleaned)

        if not is_bullet and (current is None or year_match or "|" in cleaned or " at " in cleaned.lower()):
            if current is not None:
                items.append(current)
            duration = year_match.group(0) if year_match else None
            header_text = YEAR_PATTERN.sub("", cleaned).strip(" |-–—")
            parts = [p.strip() for p in re.split(r"\s*(?:\||@|\sat\s|—|–)\s*", header_text, flags=re.IGNORECASE) if p.strip()]
            title = parts[0] if parts else header_text
            company = parts[1] if len(parts) > 1 else ""
            current = ExperienceItem(title=title, company=company, duration=duration, highlights=[])
        else:
            if current is None:
                current = ExperienceItem(title=cleaned)
            else:
                current.highlights.append(cleaned)

    if current is not None:
        items.append(current)
    return items


def _parse_projects(lines: list[str]) -> list[ProjectItem]:
    if not lines:
        return []
    items: list[ProjectItem] = []
    current: ProjectItem | None = None

    for line in lines:
        is_bullet = line.startswith(("-", "*", "•"))
        cleaned = line.lstrip("-*• ").strip()

        if not is_bullet and (current is None or "|" in cleaned or ":" in cleaned or len(cleaned) < 80):
            if current is not None:
                current.technologies = extract_skills(f"{current.name} {current.description}")
                items.append(current)
            parts = [p.strip() for p in re.split(r"\s*[|:]\s*", cleaned, maxsplit=1) if p.strip()]
            name = parts[0] if parts else cleaned
            desc = parts[1] if len(parts) > 1 else ""
            current = ProjectItem(name=name, description=desc, technologies=[])
        else:
            if current is None:
                current = ProjectItem(name=cleaned)
            else:
                current.description = f"{current.description} {cleaned}".strip()

    if current is not None:
        current.technologies = extract_skills(f"{current.name} {current.description}")
        items.append(current)
    return items


def parse_resume_pdf(pdf_bytes: bytes) -> ParsedResumeResponse:
    raw_text = extract_text_from_pdf(pdf_bytes)
    sections = _split_sections(raw_text)

    email_match = EMAIL_PATTERN.search(raw_text)
    email = email_match.group(0).lower() if email_match else None
    name = _extract_name(sections["header"], email)

    return ParsedResumeResponse(
        name=name,
        email=email,
        raw_resume_text=raw_text,
        skills=extract_skills(raw_text),
        education=_parse_education(sections["education"]),
        experience=_parse_experience(sections["experience"]),
        projects=_parse_projects(sections["projects"]),
    )
