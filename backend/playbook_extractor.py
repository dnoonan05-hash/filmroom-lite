"""Playbook formation, concept, and defensive front extraction + Playbook-First matcher."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

GENERIC_FORMATIONS: list[str] = [
    "Shotgun",
    "Under Center",
    "Pistol",
    "Empty",
    "I-Form",
    "Trips",
    "Bunch",
    "Goal Line",
    "Special",
]

GENERIC_CONCEPTS: list[str] = [
    "Inside Zone",
    "Outside Zone",
    "Power",
    "Counter",
    "Sweep",
    "QB Draw",
    "Screen",
    "Quick Slant",
    "Mesh",
    "Flood",
    "Four Verticals",
    "Play Action",
    "RPO",
]

GENERIC_FRONTS: list[str] = [
    "4-3 Over",
    "4-3 Under",
    "3-4 Odd",
    "4-2-5 Nickel",
    "3-3-5 Stack",
    "5-2 Bear",
    "Goal Line 6-2",
    "Cover 1",
    "Cover 2",
    "Cover 3",
    "Cover 4",
    "Tampa 2",
    "Zero Blitz",
]

VALID_FIELD_ZONES: list[str] = [
    "Backed Up",
    "Own Half",
    "Midfield",
    "Red Zone",
    "Goal Line",
]


VALID_PLAY_FAMILIES: set[str] = {
    "Run",
    "Pass",
    "RPO",
    "Screen",
    "Front",
    "Coverage",
}


def _normalize_play_family(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return ""
    low = s.lower()
    for fam in VALID_PLAY_FAMILIES:
        if fam.lower() == low:
            return fam
    if low in ("cov", "shell", "zone", "man"):
        return "Coverage"
    if low in ("dl", "defensive front", "defense front"):
        return "Front"
    return ""


def _infer_personnel_from_text(text: str, category: str = "formation") -> str:
    if category != "formation":
        return ""
    low = str(text or "").lower()
    m = re.search(r"\b(10|11|12|13|20|21|22|00)\s*(?:pers(?:onnel)?|p)\b", low)
    if m:
        return m.group(1)
    if re.search(r"\bempty\b", low):
        return "Empty"
    return ""


def _infer_play_family_from_text(text: str, category: str = "concept") -> str:
    low = str(text or "").lower()
    if category == "front":
        if any(k in low for k in ("cover ", "cov ", "tampa", "quarters", "shell", "blitz", "man")):
            return "Coverage"
        return "Front"
    if category == "concept":
        if "rpo" in low:
            return "RPO"
        if "screen" in low:
            return "Screen"
        if any(
            k in low
            for k in (
                "zone", "power", "counter", "sweep", "toss", "iso", "trap",
                "duo", "draw", "stretch", "wedge", "dive", "belly", "buck", "run", "qb keep",
            )
        ):
            return "Run"
        if any(
            k in low
            for k in (
                "slant", "mesh", "flood", "vert", "cross", "curl", "out", "post",
                "corner", "seam", "stick", "spacing", "wheel", "play action", "pa ", "pass", "sail", "smash", "dagger",
            )
        ):
            return "Pass"
    return ""


class ExtractedPlaybookItemSchema(BaseModel):
    category: str  # "formation" | "concept" | "front"
    name: str
    phase: str  # "Offense" | "Defense" | "Special Teams"
    personnel: str = ""
    play_family: str = ""  # "Run" | "Pass" | "RPO" | "Screen" | "Front" | "Coverage" | ""
    aliases: str = ""
    alignment_description: str = ""


class PlaybookExtractionResponseSchema(BaseModel):
    items: list[ExtractedPlaybookItemSchema]


PLAYBOOK_EXTRACTION_PROMPT = """
You are an American football playbook analyst extracting a team's terminology from uploaded playbook PDFs, diagrams, and coaching notes.
Extract EVERY distinct:
1. Formation (category="formation") — offensive, defensive, or special teams alignment
2. Run or Pass Concept (category="concept") — play calls / schemes (e.g., Power, Inside Zone, Mesh, Y-Cross)
3. Defensive Front or Coverage (category="front") — e.g., 4-2-5 Over, Bear, Cover 3 Buzz

For each item return:
- category: "formation", "concept", or "front"
- name: exact canonical playbook name
- phase: "Offense", "Defense", or "Special Teams"
- personnel: offensive personnel grouping if applicable (e.g., "11", "12", "21", "Empty", else "")
- play_family: one of "Run", "Pass", "RPO", "Screen", "Front", "Coverage", or "" if formation/unclear
- aliases: comma-separated shorthand or alternate call names if shown ("" if none)
- alignment_description: ultra-short visual cue (max 15 words: personnel, backfield, WR splits, TE/H-back placement, or front alignment)

Emit ONLY compact minified JSON with NO markdown fences matching:
{"items":[{"category":"formation","name":"Deuce Stack","phase":"Offense","personnel":"11","play_family":"","aliases":"Deuce, D-Stack","alignment_description":"11 pers, 2x2 stacked WRs right, TE attached left, pistol RB"}]}
""".strip()


def normalize_field_zone(raw: Any) -> str:
    """Normalize a field zone string to one of VALID_FIELD_ZONES or empty string."""
    s = str(raw or "").strip()
    if not s:
        return ""
    low = s.lower().replace("_", " ").replace("-", " ")
    mapping = {
        "backed up": "Backed Up",
        "backedup": "Backed Up",
        "own 1-19": "Backed Up",
        "own half": "Own Half",
        "own territory": "Own Half",
        "midfield": "Midfield",
        "mid field": "Midfield",
        "plus territory": "Midfield",
        "red zone": "Red Zone",
        "redzone": "Red Zone",
        "rz": "Red Zone",
        "goal line": "Goal Line",
        "goalline": "Goal Line",
        "gl": "Goal Line",
    }
    if low in mapping:
        return mapping[low]
    for z in VALID_FIELD_ZONES:
        if z.lower() == low:
            return z
    return ""


def _canonical_match_phase(phase: str | None) -> str | None:
    """Normalize phase for playbook lookup; returns None when unscoped, 'unknown' when side of ball unclear."""
    if phase is None:
        return None
    p = str(phase).strip().lower()
    if not p:
        return None
    if p == "unknown":
        return "unknown"
    if p.startswith("def"):
        return "defense"
    if p.startswith("spec") or p == "st":
        return "special teams"
    return "offense"


def resolve_playbook_match(
    raw_value: Any,
    category: str,
    playbook_items: list[dict[str, Any]] | None,
    *,
    default_value: str = "",
    phase: str | None = None,
) -> tuple[str, str]:
    """Match a formation/concept/front against stored playbook_items (canonical name or alias).

    When ``phase`` is supplied, matching is strictly phase-gated:
    - ``phase="Unknown"`` always returns ``(clean, "generic")``.
    - ``category="formation"`` matches only ``formation`` rows with the same phase.
    - ``category="concept"`` matches ``concept`` rows on Offense, and ``front``/``concept`` rows on Defense/Special Teams.

    Returns (canonical_or_clean_name, source) where source is "playbook" if matched, else "generic".
    """
    clean = str(raw_value or "").strip()[:60]
    if not clean:
        return default_value, "generic"

    wanted_phase = _canonical_match_phase(phase)
    if wanted_phase == "unknown":
        return clean, "generic"

    if category == "formation":
        target_cats = {"formation"}
    elif wanted_phase == "offense":
        target_cats = {"concept"}
    else:
        target_cats = {"concept", "front"}

    low = clean.lower()

    for item in playbook_items or []:
        if str(item.get("category") or "formation").lower() not in target_cats:
            continue
        if wanted_phase is not None:
            item_phase = _canonical_match_phase(item.get("phase") or "Offense")
            if item_phase != wanted_phase:
                continue
        item_name = str(item.get("name") or "").strip()
        if not item_name:
            continue
        if item_name.lower() == low:
            return item_name, "playbook"
        aliases = [a.strip() for a in str(item.get("aliases") or "").replace(";", ",").split(",") if a.strip()]
        for alias in aliases:
            if alias.lower() == low:
                return item_name, "playbook"

    return clean, "generic"


def extract_text_from_playbook_file(file_path: Path, mime_type: str = "") -> str:
    """Best-effort local text extraction from uploaded PDF or plain text playbook files."""
    p = Path(file_path)
    if not p.is_file():
        return ""
    mime = (mime_type or "").lower()
    suffix = p.suffix.lower()

    if mime.startswith("text/") or suffix in (".txt", ".md", ".csv"):
        try:
            return p.read_text(encoding="utf-8", errors="ignore")[:30000]
        except OSError:
            return ""

    if "pdf" in mime or suffix == ".pdf":
        # 1. Try pdftotext if installed
        if shutil.which("pdftotext"):
            try:
                res = subprocess.run(
                    ["pdftotext", str(p), "-"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if res.returncode == 0 and res.stdout.strip():
                    return res.stdout[:30000]
            except Exception:
                pass
        # 2. Try pypdf / PyPDF2 if available
        for mod_name in ("pypdf", "PyPDF2"):
            try:
                mod = __import__(mod_name)
                reader = mod.PdfReader(str(p))
                chunks = [(page.extract_text() or "") for page in reader.pages[:40]]
                joined = "\n".join(chunks).strip()
                if joined:
                    return joined[:30000]
            except Exception:
                pass
        # 3. Lightweight fallback: scan printable parenthesized PDF text strings / plain UTF-8 lines
        try:
            raw_bytes = p.read_bytes()[:500_000]
            decoded = raw_bytes.decode("latin-1", errors="ignore")
            paren_texts = re.findall(r"\(([^()]{3,200})\)", decoded)
            cleaned = [
                re.sub(r"\\([()\\])", r"\1", t).strip()
                for t in paren_texts
                if any(ch.isalpha() for ch in t)
            ]
            if cleaned:
                return "\n".join(cleaned)[:30000]
            # Also handle plain-text mock PDFs in unit tests
            printable_lines = [
                ln.strip()
                for ln in decoded.splitlines()
                if ln.strip() and not ln.startswith("%PDF") and any(c.isalpha() for c in ln)
            ]
            return "\n".join(printable_lines)[:30000]
        except Exception:
            return ""

    return ""


def _infer_phase_from_text(text: str, default_phase: str = "Offense") -> str:
    low = text.lower()
    if any(k in low for k in ("defense", "defensive", "cover ", "blitz", "front", "nickel", "dime", "3-4", "4-3", "4-2-5", "3-3-5", "bear")):
        return "Defense"
    if any(k in low for k in ("special teams", "punt", "kickoff", "kick return", "fg ", "pat")):
        return "Special Teams"
    return default_phase


def _split_name_and_aliases(raw_head: str) -> tuple[str, str]:
    """Parse 'Deuce Stack (aliases: Deuce, D-Stack)' or 'Rhino Power (RP)' -> (name, aliases)."""
    head = raw_head.strip(" -*•\t")
    aliases = ""
    m = re.search(r"\(([^)]+)\)\s*$", head)
    if m:
        inside = m.group(1).strip()
        head = head[: m.start()].strip()
        inside = re.sub(r"^(?:aliases?|aka|shorthand)\s*[:=]\s*", "", inside, flags=re.IGNORECASE)
        aliases = ", ".join(a.strip() for a in inside.replace(";", ",").split(",") if a.strip())
    return head.strip(), aliases


def parse_playbook_items_from_text(
    playbook_text: str = "",
    custom_formations: str = "",
) -> list[dict[str, Any]]:
    """Deterministically extract formations, concepts, fronts, aliases & alignment cues from playbook text."""
    extracted: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _add(
        category: str,
        name: str,
        phase: str,
        aliases: str = "",
        desc: str = "",
        personnel: str = "",
        play_family: str = "",
    ) -> None:
        clean_name = name.strip(" :-\t•*")[:60]
        if not clean_name or len(clean_name) < 2:
            return
        key = (category, clean_name.lower())
        if key in seen:
            return
        seen.add(key)
        combined = f"{clean_name} {desc}"
        eff_pers = (personnel.strip() or _infer_personnel_from_text(combined, category))[:24]
        eff_fam = (_normalize_play_family(play_family) or _infer_play_family_from_text(combined, category))[:24]
        extracted.append(
            {
                "category": category,
                "name": clean_name,
                "phase": phase,
                "personnel": eff_pers,
                "play_family": eff_fam,
                "aliases": aliases.strip()[:200],
                "alignment_description": desc.strip()[:300],
            }
        )

    # 1. Explicit comma/newline-separated custom_formations list
    for raw_f in str(custom_formations or "").replace("\n", ",").split(","):
        if not raw_f.strip():
            continue
        nm, als = _split_name_and_aliases(raw_f)
        _add("formation", nm, _infer_phase_from_text(raw_f, "Offense"), als, "")

    # 2. Structured / bulleted lines in playbook text or extracted PDF text
    current_cat: str | None = None
    current_phase = "Offense"

    for raw_line in str(playbook_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower().rstrip(":")

        # Detect section headers
        if len(line) <= 60 and (line.endswith(":") or line.startswith("#") or line.isupper()):
            clean_hdr = low.lstrip("# ").strip()
            if any(k in clean_hdr for k in ("defensive front", "defense front", "fronts", "coverages", "defense")):
                current_cat = "front"
                current_phase = "Defense"
                continue
            if any(k in clean_hdr for k in ("special teams", "kicking")):
                current_cat = "formation"
                current_phase = "Special Teams"
                continue
            if any(k in clean_hdr for k in ("formation", "alignment", "sets")):
                current_cat = "formation"
                current_phase = "Defense" if "def" in clean_hdr else "Offense"
                continue
            if any(k in clean_hdr for k in ("concept", "run game", "pass game", "plays", "schemes")):
                current_cat = "concept"
                current_phase = "Defense" if "def" in clean_hdr else "Offense"
                continue

        # Detect explicit inline prefix: "Formation: ...", "Concept: ...", "Front: ..."
        m_prefix = re.match(
            r"^(?:[-*•]\s*)?(formation|defensive\s+formation|offense\s+formation|concept|run\s+concept|pass\s+concept|front|defensive\s+front|coverage)\s*:\s*(.+)$",
            line,
            flags=re.IGNORECASE,
        )
        if m_prefix:
            tag = m_prefix.group(1).lower()
            rest = m_prefix.group(2).strip()
            if "front" in tag or "coverage" in tag:
                cat = "front"
                ph = "Defense"
            elif "concept" in tag:
                cat = "concept"
                ph = _infer_phase_from_text(rest, "Offense")
            else:
                cat = "formation"
                ph = "Defense" if "def" in tag else _infer_phase_from_text(rest, "Offense")

            # Split name from description on " - ", " — ", or ":"
            parts = re.split(r"\s+[—–-]\s+|:\s+", rest, maxsplit=1)
            nm, als = _split_name_and_aliases(parts[0])
            desc = parts[1].strip() if len(parts) > 1 else ""
            _add(cat, nm, ph, als, desc)
            continue

        # Detect "Name (Alias): description" or "Name - description"
        m_entry = re.match(r"^(?:[-*•]\s*)?([A-Za-z0-9][A-Za-z0-9\s/+'\-]{1,42}(?:\([^)]{1,60}\))?)\s*(?::|\s+[—–-]\s+)\s*(.+)$", line)
        if m_entry:
            head_raw = m_entry.group(1).strip()
            desc = m_entry.group(2).strip()
            nm, als = _split_name_and_aliases(head_raw)
            if current_cat is not None:
                cat = current_cat
                ph = _infer_phase_from_text(f"{nm} {desc}", current_phase)
            else:
                combined_low = f"{nm} {desc}".lower()
                if any(k in combined_low for k in ("4-3", "3-4", "4-2-5", "3-3-5", "5-2", "cover ", "blitz", "shade", "dl ", "front")):
                    cat = "front"
                    ph = "Defense"
                elif any(k in combined_low for k in ("wr", "te ", "tight end", "backfield", "pistol", "gun", "shotgun", "personnel", "2x2", "3x1", "bunch", "trips", "stack", "wing", "split", "alignment")):
                    cat = "formation"
                    ph = _infer_phase_from_text(combined_low, "Offense")
                else:
                    cat = "concept"
                    ph = _infer_phase_from_text(combined_low, "Offense")
            _add(cat, nm, ph, als, desc)

    return extracted


def extract_playbook_items_with_gemini(
    api_key: str,
    model_name: str,
    playbook_files: list[dict[str, Any]],
    playbook_text: str = "",
    custom_formations: str = "",
) -> list[dict[str, Any]]:
    """Use Gemini 3.x structured output to extract formations, concepts & fronts from playbook PDFs/diagrams."""
    from google import genai
    from google.genai import types
    from backend.gemini_analyzer import (
        INLINE_PLAYBOOK_MAX_BYTES,
        build_gemini_generation_config,
        strip_markdown_fences,
    )

    contents: list[Any] = []
    for pf in playbook_files or []:
        p = Path(pf.get("stored_path") or "")
        mime = str(pf.get("mime_type") or "")
        if p.is_file() and mime and p.stat().st_size <= INLINE_PLAYBOOK_MAX_BYTES:
            contents.append(types.Part.from_bytes(data=p.read_bytes(), mime_type=mime))

    text_bits = [PLAYBOOK_EXTRACTION_PROMPT]
    if custom_formations.strip():
        text_bits.append(f"CUSTOM FORMATIONS LIST:\n{custom_formations.strip()}")
    if playbook_text.strip():
        text_bits.append(f"COACH PLAYBOOK NOTES:\n{playbook_text.strip()[:12000]}")
    contents.append("\n\n".join(text_bits))

    client = genai.Client(api_key=api_key)
    gen_config = build_gemini_generation_config(
        thinking_level="low",
        response_schema=PlaybookExtractionResponseSchema,
        max_output_tokens=8192,
    )
    resp = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=gen_config,
    )
    cleaned = strip_markdown_fences(resp.text or '{"items":[]}')
    data = json.loads(cleaned)
    raw_items = data.get("items", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    out: list[dict[str, Any]] = []
    for it in raw_items:
        if not isinstance(it, dict):
            continue
        nm = str(it.get("name") or "").strip()
        if not nm:
            continue
        out.append(
            {
                "category": str(it.get("category") or "formation").strip().lower(),
                "name": nm,
                "phase": str(it.get("phase") or "Offense").strip(),
                "personnel": str(it.get("personnel") or "").strip()[:24],
                "play_family": _normalize_play_family(it.get("play_family")),
                "aliases": str(it.get("aliases") or "").strip(),
                "alignment_description": str(it.get("alignment_description") or "").strip(),
            }
        )
    return out


def extract_and_persist_playbook_items(
    db: Any,
    settings: Any,
    *,
    source_file_id: int | None = None,
    use_gemini: bool = True,
    gemini_extractor: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Extract playbook formations/concepts/fronts from uploaded files + notes and upsert into SQLite."""
    profile = db.get_team_profile()
    files = db.list_playbook_files()
    if source_file_id is not None:
        target_files = [f for f in files if f["id"] == source_file_id]
    else:
        target_files = files

    combined_text_parts: list[str] = []
    if profile.get("playbook_text"):
        combined_text_parts.append(str(profile["playbook_text"]))
    for f in target_files:
        p = Path(f.get("stored_path") or "")
        if p.is_file():
            file_txt = extract_text_from_playbook_file(p, f.get("mime_type", ""))
            if file_txt:
                combined_text_parts.append(file_txt)

    local_items = parse_playbook_items_from_text(
        playbook_text="\n\n".join(combined_text_parts),
        custom_formations=str(profile.get("custom_formations") or ""),
    )

    method = "local_parser"
    gemini_items: list[dict[str, Any]] = []
    has_files = any(Path(f.get("stored_path") or "").is_file() for f in target_files)
    if use_gemini and (gemini_extractor is not None or (getattr(settings, "gemini_api_key", "") and has_files)):
        try:
            fn = gemini_extractor or extract_playbook_items_with_gemini
            model_name = getattr(settings, "gemini_segmentation_model", "models/gemini-3.5-flash-lite")
            gemini_items = fn(
                getattr(settings, "gemini_api_key", ""),
                model_name,
                target_files,
                playbook_text=str(profile.get("playbook_text") or ""),
                custom_formations=str(profile.get("custom_formations") or ""),
            )
            if gemini_items:
                method = "gemini+local" if local_items else "gemini"
        except Exception:
            # Graceful fallback to local parser if Gemini extraction fails/offline
            gemini_items = []

    saved_items: list[dict[str, Any]] = []
    for item in gemini_items + local_items:
        try:
            saved = db.upsert_playbook_item(
                name=item["name"],
                category=item.get("category", "formation"),
                phase=item.get("phase", "Offense"),
                personnel=item.get("personnel", ""),
                play_family=item.get("play_family", ""),
                aliases=item.get("aliases", ""),
                alignment_description=item.get("alignment_description", ""),
                source_file_id=source_file_id,
            )
            saved_items.append(saved)
        except ValueError:
            continue

    return {
        "extracted_count": len(saved_items),
        "method": method,
        "items": db.list_playbook_items(),
    }
