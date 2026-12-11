"""Clinical Named Entity Recognition (NER) and terminology normalization (SNOMED-CT, ICD-10-CM, RxNorm)."""

import re
from dataclasses import dataclass
from typing import Literal, Optional

from app.models.triage import NormalizedClinicalEntity


@dataclass(frozen=True)
class ConceptEntry:
    canonical: str
    entity_type: Literal["SYMPTOM", "CONDITION", "MEDICATION", "ALLERGY", "ANATOMY"]
    system: Literal["SNOMED-CT", "ICD-10-CM", "RxNorm"]
    code: str
    patterns: tuple[str, ...]
    is_warning_sign: bool = False


# Verified standard terminology mappings (SNOMED-CT, ICD-10-CM, RxNorm) supporting EN + FR
CLINICAL_CONCEPTS: tuple[ConceptEntry, ...] = (
    # Symptoms (SNOMED-CT)
    ConceptEntry(
        canonical="Chest pain",
        entity_type="SYMPTOM",
        system="SNOMED-CT",
        code="29857009",
        patterns=(
            r"\bchest pain\b",
            r"\bchest discomfort\b",
            r"\bchest tightness\b",
            r"\bangina\b",
            r"\bdouleur thoracique\b",
            r"\bdouleur [àa] la poitrine\b",
            r"\boppression thoracique\b",
        ),
        is_warning_sign=True,
    ),
    ConceptEntry(
        canonical="Difficulty breathing",
        entity_type="SYMPTOM",
        system="SNOMED-CT",
        code="267036007",
        patterns=(
            r"\bdifficulty breathing\b",
            r"\bshortness of breath\b",
            r"\bdyspnea\b",
            r"\bbreathless(?:ness)?\b",
            r"\bmal [àa] respirer\b",
            r"\bdifficult[ée]s? respiratoires?\b",
            r"\bessoufflement\b",
            r"\bdyspn[ée]e\b",
        ),
        is_warning_sign=True,
    ),
    ConceptEntry(
        canonical="Fever",
        entity_type="SYMPTOM",
        system="SNOMED-CT",
        code="386661006",
        patterns=(r"\bfever\b", r"\bchills\b", r"\bpyrexia\b", r"\bfi[èe]vre\b", r"\bfrissons\b"),
    ),
    ConceptEntry(
        canonical="Cough",
        entity_type="SYMPTOM",
        system="SNOMED-CT",
        code="49727002",
        patterns=(r"\bcough\b", r"\btoux\b"),
    ),
    ConceptEntry(
        canonical="Dizziness",
        entity_type="SYMPTOM",
        system="SNOMED-CT",
        code="404640003",
        patterns=(
            r"\bdizziness\b",
            r"\blightheaded(?:ness)?\b",
            r"\bsyncope\b",
            r"\bfainting\b",
            r"\bvertiges?\b",
            r"\b[ée]tourdissements?\b",
        ),
    ),
    ConceptEntry(
        canonical="Nausea / Vomiting",
        entity_type="SYMPTOM",
        system="SNOMED-CT",
        code="422587007",
        patterns=(r"\bnausea\b", r"\bvomiting\b", r"\bnaus[ée]es?\b", r"\bvomissements?\b"),
    ),
    ConceptEntry(
        canonical="Abdominal pain",
        entity_type="SYMPTOM",
        system="SNOMED-CT",
        code="21522001",
        patterns=(
            r"\babdominal pain\b",
            r"\bstomach pain\b",
            r"\bdouleur abdominale\b",
            r"\bmal au ventre\b",
        ),
    ),
    ConceptEntry(
        canonical="Headache",
        entity_type="SYMPTOM",
        system="SNOMED-CT",
        code="25064002",
        patterns=(r"\bheadache\b", r"\bmigraine\b", r"\bmal de t[êe]te\b", r"\bc[ée]phal[ée]es?\b"),
    ),
    ConceptEntry(
        canonical="Altered mental status",
        entity_type="SYMPTOM",
        system="SNOMED-CT",
        code="419284004",
        patterns=(r"\bconfusion\b", r"\baltered mental status\b", r"\bunresponsive\b", r"\bd[ée]sorientation\b"),
        is_warning_sign=True,
    ),
    ConceptEntry(
        canonical="Slurred speech",
        entity_type="SYMPTOM",
        system="SNOMED-CT",
        code="289195008",
        patterns=(r"\bslurred speech\b", r"\bdysarthria\b", r"\btrouble de la parole\b"),
        is_warning_sign=True,
    ),
    ConceptEntry(
        canonical="Facial droop",
        entity_type="SYMPTOM",
        system="SNOMED-CT",
        code="398979000",
        patterns=(r"\bfacial droop\b", r"\basym[ée]trie faciale\b"),
        is_warning_sign=True,
    ),
    ConceptEntry(
        canonical="Weakness",
        entity_type="SYMPTOM",
        system="SNOMED-CT",
        code="13791008",
        patterns=(r"\bsudden weakness\b", r"\bweakness\b", r"\bfaiblesse\b"),
    ),
    ConceptEntry(
        canonical="Palpitations",
        entity_type="SYMPTOM",
        system="SNOMED-CT",
        code="80313002",
        patterns=(r"\bpalpitations\b",),
    ),
    ConceptEntry(
        canonical="Diaphoresis",
        entity_type="SYMPTOM",
        system="SNOMED-CT",
        code="415690000",
        patterns=(r"\bsweating\b", r"\bdiaphoresis\b", r"\bsueurs?\b"),
        is_warning_sign=True,
    ),
    # Chronic / Past Medical Conditions (ICD-10-CM)
    ConceptEntry(
        canonical="Hypertension",
        entity_type="CONDITION",
        system="ICD-10-CM",
        code="I10",
        patterns=(r"\bhypertension\b", r"\bhigh blood pressure\b", r"\bhta\b"),
    ),
    ConceptEntry(
        canonical="Diabetes",
        entity_type="CONDITION",
        system="ICD-10-CM",
        code="E11",
        patterns=(r"\bdiabetes\b", r"\bdiab[èe]te\b"),
    ),
    ConceptEntry(
        canonical="Asthma",
        entity_type="CONDITION",
        system="ICD-10-CM",
        code="J45",
        patterns=(r"\basthma\b", r"\basthme\b"),
    ),
    ConceptEntry(
        canonical="COPD",
        entity_type="CONDITION",
        system="ICD-10-CM",
        code="J44",
        patterns=(r"\bcopd\b", r"\bbpco\b"),
    ),
    ConceptEntry(
        canonical="Coronary Artery Disease",
        entity_type="CONDITION",
        system="ICD-10-CM",
        code="I25.1",
        patterns=(r"\bcoronary artery disease\b", r"\bcoronaropathie\b"),
    ),
    ConceptEntry(
        canonical="Heart Failure",
        entity_type="CONDITION",
        system="ICD-10-CM",
        code="I50",
        patterns=(r"\bheart failure\b", r"\binsuffisance cardiaque\b"),
    ),
    ConceptEntry(
        canonical="Atrial Fibrillation",
        entity_type="CONDITION",
        system="ICD-10-CM",
        code="I48",
        patterns=(r"\batrial fibrillation\b", r"\bfibrillation auriculaire\b"),
    ),
    ConceptEntry(
        canonical="Stroke",
        entity_type="CONDITION",
        system="ICD-10-CM",
        code="I63",
        patterns=(r"\bstroke\b", r"\bavc\b"),
    ),
    ConceptEntry(
        canonical="Kidney Disease",
        entity_type="CONDITION",
        system="ICD-10-CM",
        code="N18",
        patterns=(r"\bkidney disease\b", r"\binsuffisance r[ée]nale\b"),
    ),
    ConceptEntry(
        canonical="Cancer",
        entity_type="CONDITION",
        system="ICD-10-CM",
        code="C80.1",
        patterns=(r"\bcancer\b",),
    ),
    # Medications & Common Allergens (RxNorm)
    ConceptEntry(
        canonical="aspirin",
        entity_type="MEDICATION",
        system="RxNorm",
        code="1191",
        patterns=(r"\baspirin\b", r"\baspirine\b"),
    ),
    ConceptEntry(
        canonical="lisinopril",
        entity_type="MEDICATION",
        system="RxNorm",
        code="29046",
        patterns=(r"\blisinopril\b",),
    ),
    ConceptEntry(
        canonical="metformin",
        entity_type="MEDICATION",
        system="RxNorm",
        code="6809",
        patterns=(r"\bmetformin\b", r"\bmetformine\b"),
    ),
    ConceptEntry(
        canonical="atorvastatin",
        entity_type="MEDICATION",
        system="RxNorm",
        code="83367",
        patterns=(r"\batorvastatin\b", r"\batorvastatine\b"),
    ),
    ConceptEntry(
        canonical="insulin",
        entity_type="MEDICATION",
        system="RxNorm",
        code="5856",
        patterns=(r"\binsulin\b", r"\binsuline\b"),
    ),
    ConceptEntry(
        canonical="albuterol",
        entity_type="MEDICATION",
        system="RxNorm",
        code="435",
        patterns=(r"\balbuterol\b", r"\bsalbutamol\b"),
    ),
    ConceptEntry(
        canonical="ibuprofen",
        entity_type="MEDICATION",
        system="RxNorm",
        code="5640",
        patterns=(r"\bibuprofen\b", r"\bibuprof[èe]ne\b"),
    ),
    ConceptEntry(
        canonical="warfarin",
        entity_type="MEDICATION",
        system="RxNorm",
        code="11289",
        patterns=(r"\bwarfarin\b", r"\bwarfarine\b"),
    ),
    ConceptEntry(
        canonical="penicillin",
        entity_type="ALLERGY",
        system="RxNorm",
        code="70618",
        patterns=(r"\bpenicillin\b", r"\bp[ée]nicilline\b"),
    ),
    ConceptEntry(
        canonical="amoxicillin",
        entity_type="ALLERGY",
        system="RxNorm",
        code="723",
        patterns=(r"\bamoxicillin\b", r"\bamoxicilline\b"),
    ),
    # Anatomical Locations (SNOMED-CT)
    ConceptEntry("chest", "ANATOMY", "SNOMED-CT", "51185008", (r"\bchest\b", r"\bthorax\b", r"\bpoitrine\b")),
    ConceptEntry("abdomen", "ANATOMY", "SNOMED-CT", "818983003", (r"\babdomen\b", r"\bventre\b")),
    ConceptEntry("head", "ANATOMY", "SNOMED-CT", "69536005", (r"\bhead\b", r"\bt[êe]te\b")),
    ConceptEntry("left arm", "ANATOMY", "SNOMED-CT", "368208006", (r"\bleft arm\b", r"\bbras gauche\b")),
    ConceptEntry("right arm", "ANATOMY", "SNOMED-CT", "368209003", (r"\bright arm\b", r"\bbras droit\b")),
    ConceptEntry("neck", "ANATOMY", "SNOMED-CT", "45048000", (r"\bneck\b", r"\bcou\b")),
    ConceptEntry("jaw", "ANATOMY", "SNOMED-CT", "661005", (r"\bjaw\b", r"\bm[âa]choire\b")),
    ConceptEntry("back", "ANATOMY", "SNOMED-CT", "77568009", (r"\bback\b", r"\bdos\b")),
    ConceptEntry("lungs", "ANATOMY", "SNOMED-CT", "39607008", (r"\blungs\b", r"\bpoumons\b")),
    ConceptEntry("leg", "ANATOMY", "SNOMED-CT", "61685007", (r"\bleg\b", r"\bjambe\b")),
)

NEGATION_CUES = (
    r"\bno\b",
    r"\bnot\b",
    r"\bdon't have\b",
    r"\bdo not have\b",
    r"\bdoesn't have\b",
    r"\bdoes not have\b",
    r"\bdidn't have\b",
    r"\bnever had\b",
    r"\bno history of\b",
    r"\bdenies\b",
    r"\bwithout\b",
    r"\bnegative for\b",
    r"\babsent\b",
    r"\bruled out\b",
    r"\bpas de\b",
    r"\bpas d'",
    r"\bn'ai pas\b",
    r"\bn'a pas\b",
    r"\bnie\b",
    r"\bsans\b",
    r"\baucun(?:e)?\b",
    r"\babsence de\b",
)

UNCERTAINTY_CUES = (
    r"\bpossible\b",
    r"\bunsure\b",
    r"\buncertain\b",
    r"\bmaybe\b",
    r"\bsuspected\b",
    r"\bintermittent\b",
    r"\bunclear\b",
    r"\bpeut-[êe]tre\b",
    r"\bprobable\b",
    r"\bsuspect[ée]?\b",
)

HISTORICAL_CUES = (
    r"\bhistory of\b",
    r"\bpast medical history\b",
    r"\bprevious(?:ly)?\b",
    r"\bprior\b",
    r"\bchildhood\b",
    r"\byears ago\b",
    r"\bused to have\b",
    r"\bresolved\b",
    r"\bant[ée]c[ée]dents?\b",
    r"\bancien(?:ne)?\b",
    r"\bautrefois\b",
    r"\bil y a \d+ ans\b",
)

CURRENT_CUES = (
    r"\bcurrently\b",
    r"\btoday\b",
    r"\bnow\b",
    r"\bacute\b",
    r"\bonset\b",
    r"\bfor \d+\b",
    r"\bsince\b",
    r"\bactuellement\b",
    r"\baujourd'hui\b",
    r"\bdepuis\b",
    r"\bce matin\b",
)

SEVERITY_CUES = (
    (r"\bsevere\b|\bs[ée]v[èe]re\b", "severe"),
    (r"\bacute\b|\baigu[ëe]?\b", "acute"),
    (r"\bmoderate\b|\bmod[ée]r[ée]e?\b", "moderate"),
    (r"\bmild\b|\bl[ée]ger(?:e)?\b", "mild"),
)


def _clause_before(text_lower: str, match_start: int) -> str:
    window = text_lower[max(0, match_start - 48) : match_start]
    # Restrict scope to the current clause or coordination boundary
    parts = re.split(r"[.;,\n]|\bbut\b|\bhowever\b|\bmais\b", window)
    return parts[-1]


def _has_cue_before(text_lower: str, match_start: int, cues: tuple[str, ...]) -> bool:
    clause = _clause_before(text_lower, match_start)
    return any(re.search(cue, clause) for cue in cues)


def _infer_temporal_status(
    text_lower: str,
    match_start: int,
    match_end: int,
    entity_type: str,
) -> Literal["current", "historical", "unknown"]:
    before = _clause_before(text_lower, match_start)
    after = re.split(r"[.;,\n]|\bbut\b|\bmais\b", text_lower[match_end : match_end + 36])[0]
    scope = f"{before} {after}"

    if any(re.search(cue, scope) for cue in HISTORICAL_CUES):
        return "historical"
    if any(re.search(cue, scope) for cue in CURRENT_CUES):
        return "current"
    if entity_type == "CONDITION":
        return "historical"
    return "current"


def _extract_severity_near(text_lower: str, match_start: int) -> Optional[str]:
    window = text_lower[max(0, match_start - 20) : match_start]
    for pattern, label in SEVERITY_CUES:
        if re.search(pattern, window):
            return label
    return None


def extract_normalized_entities(text: str) -> tuple[list[NormalizedClinicalEntity], set[str]]:
    """Run deterministic clinical NER and terminology mapping over text.

    Returns (entities, warning_sign_canonicals).
    """
    if not text.strip():
        return [], set()

    text_lower = text.lower()
    entities: list[NormalizedClinicalEntity] = []
    warning_signs: set[str] = set()
    seen_spans: set[tuple[str, str, bool]] = set()

    for entry in CLINICAL_CONCEPTS:
        for pattern in entry.patterns:
            for m in re.finditer(pattern, text_lower):
                negated = _has_cue_before(text_lower, m.start(), NEGATION_CUES)
                uncertain = _has_cue_before(text_lower, m.start(), UNCERTAINTY_CUES)
                severity = _extract_severity_near(text_lower, m.start())

                dedup_key = (entry.canonical, entry.entity_type, negated)
                if dedup_key in seen_spans:
                    continue
                seen_spans.add(dedup_key)

                # If a medication appears inside an explicit allergy clause, tag as ALLERGY
                effective_type = entry.entity_type
                preceding = text_lower[max(0, m.start() - 25) : m.start()]
                if effective_type == "MEDICATION" and re.search(r"allerg", preceding):
                    effective_type = "ALLERGY"

                temporal_status = _infer_temporal_status(text_lower, m.start(), m.end(), effective_type)
                ent_confidence = 0.55 if uncertain else 0.90

                entities.append(
                    NormalizedClinicalEntity(
                        surface_text=text[m.start() : m.end()],
                        canonical_term=entry.canonical,
                        entity_type=effective_type,
                        terminology_system=entry.system,
                        concept_code=entry.code,
                        negated=negated,
                        uncertain=uncertain,
                        temporal_status=temporal_status,
                        severity=severity,
                        confidence=ent_confidence,
                        start_char=m.start(),
                        end_char=m.end(),
                    )
                )
                if entry.is_warning_sign and not negated and temporal_status != "historical":
                    warning_signs.add(entry.canonical)

    return entities, warning_signs


def normalize_llm_term(
    term: str,
    entity_type: Literal["SYMPTOM", "CONDITION", "MEDICATION", "ALLERGY", "ANATOMY"],
    *,
    negated: bool = False,
) -> NormalizedClinicalEntity:
    """Map an LLM-extracted clinical term to a verified code, or mark UNMAPPED."""
    cleaned = term.strip()
    lower = cleaned.lower()
    for entry in CLINICAL_CONCEPTS:
        if entry.canonical.lower() == lower or any(re.search(p, lower) for p in entry.patterns):
            return NormalizedClinicalEntity(
                surface_text=cleaned,
                canonical_term=entry.canonical,
                entity_type=entity_type,
                terminology_system=entry.system,
                concept_code=entry.code,
                negated=negated,
            )

    return NormalizedClinicalEntity(
        surface_text=cleaned,
        canonical_term=cleaned,
        entity_type=entity_type,
        terminology_system="UNMAPPED",
        concept_code=None,
        negated=negated,
    )


def summarize_terminology_codes(entities: list[NormalizedClinicalEntity]) -> dict[str, list[str]]:
    """Group unique terminology codes by system (e.g. SNOMED-CT, ICD-10-CM, RxNorm)."""
    grouped: dict[str, list[str]] = {}
    for ent in entities:
        if ent.terminology_system == "UNMAPPED" or not ent.concept_code or ent.negated:
            continue
        bucket = grouped.setdefault(ent.terminology_system, [])
        formatted = f"{ent.concept_code} ({ent.canonical_term})"
        if formatted not in bucket:
            bucket.append(formatted)
    return grouped
