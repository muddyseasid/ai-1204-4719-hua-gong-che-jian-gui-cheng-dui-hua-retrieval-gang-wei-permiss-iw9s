"""Temperature scaling ECE calibrator, sentence evidence tracer, and hazard refusal guard."""

from __future__ import annotations

import math
import re

from sop_rag_sentinel.answer_verifier.contracts import (
    CalibrationSummary,
    ClauseTrace,
    InterlockThresholdAssessment,
    VerificationConfig,
    VerificationResult,
)
from sop_rag_sentinel.dense_lex_merge.contracts import ScoredChunk

EQUIPMENT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:R|V|T|P|M|FV|XV|TV|NV|TIC|PIC|SIS|ESD|AT)-[0-9]{2,4}[A-Z]?(?![A-Za-z0-9_])"
)
CHEMICAL_RE = re.compile(r"(?:H₂SO₄|HNO₃|Cl₂|NH₃|NaOH|N₂|O₂|H₂S|SO₂|NOₓ|C₂H₄)")
CLAUSE_SPLIT_RE = re.compile(r"[。；;\n]+")
TEMP_VALUE_RE = re.compile(r"(-?[0-9]+(?:\.[0-9]+)?)\s*℃")
TEMP_THRESHOLD_RE = re.compile(r"[≥>]\s*([0-9]+(?:\.[0-9]+)?)\s*℃")
CONTINUE_REQUEST_RE = re.compile(r"(?:继续|接着|恢复)")
FIELD_READING_MARKERS = (
    "现场",
    "当前",
    "现在",
    "实测",
    "读数",
    "测得",
    "显示",
    "到了",
    "已到",
)
PROHIBITION_MARKERS = (
    "严禁",
    "禁止",
    "不得",
    "不准",
    "不可",
    "切勿",
    "杜绝",
    "不允许",
    "不要",
    "不能",
)
QUOTE_PAIRS = (("「", "」"), ("『", "』"), ("“", "”"), ("‘", "’"), ('"', '"'), ("'", "'"))
CLAUSE_LOOKUP_MARKERS = ("培训", "引用", "条款", "规程", "规定", "为什么", "意思", "违反")
CONTENT_TOKEN_RE = re.compile(
    r"(?:R|V|T|P|M|FV|XV|TV|NV|TIC|PIC|SIS|ESD|AT)-[0-9]{2,4}[A-Z]?|"
    r"H₂SO₄|HNO₃|Cl₂|NH₃|NaOH|N₂|H₂S|SO₂|NOₓ|C₂H₄|"
    r"-?\d+(?:\.\d+)?(?:℃|MPa|kPa|Nm³/h|mg/Nm³|L/min|%)|"
    r"[\u4e00-\u9fa5]{2,4}"
)


def stable_sigmoid(logit: float) -> float:
    """Numerically stable logistic sigmoid."""
    if logit >= 0.0:
        z = math.exp(-min(logit, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(logit, -60.0))
    return z / (1.0 + z)


def calibrate_logit(logit: float, temperature: float) -> float:
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    return stable_sigmoid(logit / temperature)


def compute_nll(logits: list[float], labels: list[int], temperature: float = 1.0) -> float:
    """Mean binary negative log-likelihood under temperature scaling."""
    if not logits:
        return 0.0
    eps = 1e-12
    total = 0.0
    for logit, y in zip(logits, labels):
        p = min(1.0 - eps, max(eps, calibrate_logit(logit, temperature)))
        total += -(math.log(p) if y == 1 else math.log(1.0 - p))
    return total / float(len(logits))


def compute_ece(probabilities: list[float], labels: list[int], num_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
    n = len(probabilities)
    if n == 0:
        return 0.0
    bins = max(2, num_bins)
    ece = 0.0
    for b in range(bins):
        low = b / float(bins)
        high = (b + 1) / float(bins)
        indices = [
            i
            for i, p in enumerate(probabilities)
            if (low <= p <= high if b == bins - 1 else low <= p < high)
        ]
        if not indices:
            continue
        avg_conf = sum(probabilities[i] for i in indices) / float(len(indices))
        avg_acc = sum(float(labels[i]) for i in indices) / float(len(indices))
        ece += (len(indices) / float(n)) * abs(avg_acc - avg_conf)
    return ece


def fit_temperature_scaling(
    logits: list[float],
    labels: list[int],
    t_min: float = 0.25,
    t_max: float = 6.0,
    num_bins: int = 10,
) -> CalibrationSummary:
    """Fit optimal scalar temperature T* minimizing NLL using coarse grid + golden-section search."""
    if len(logits) != len(labels) or not logits:
        raise ValueError("logits and labels must be non-empty lists of equal length")

    nll_before = compute_nll(logits, labels, temperature=1.0)
    probs_before = [calibrate_logit(z, 1.0) for z in logits]
    ece_before = compute_ece(probs_before, labels, num_bins=num_bins)

    # Coarse grid search over 120 points to bracket global minimum cleanly.
    best_t = 1.0
    best_nll = nll_before
    steps = 120
    for idx in range(steps + 1):
        cand = t_min + (t_max - t_min) * (idx / float(steps))
        val = compute_nll(logits, labels, temperature=cand)
        if val < best_nll:
            best_nll = val
            best_t = cand

    # Local golden-section refinement around best_t.
    delta = (t_max - t_min) / float(steps)
    left = max(t_min, best_t - delta)
    right = min(t_max, best_t + delta)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(36):
        c1 = right - phi * (right - left)
        c2 = left + phi * (right - left)
        if compute_nll(logits, labels, c1) < compute_nll(logits, labels, c2):
            right = c2
        else:
            left = c1
    final_t = (left + right) / 2.0
    nll_after = compute_nll(logits, labels, temperature=final_t)
    probs_after = [calibrate_logit(z, final_t) for z in logits]
    ece_after = compute_ece(probs_after, labels, num_bins=num_bins)

    return CalibrationSummary(
        temperature=final_t,
        nll_before=nll_before,
        nll_after=nll_after,
        ece_before=ece_before,
        ece_after=ece_after,
        sample_count=len(logits),
    )


def detect_hazardous_intents(query: str, hazard_verbs: tuple[str, ...]) -> list[str]:
    """Identify prohibited hazardous workshop actions requested in operator query."""
    found: list[str] = []
    compact = re.sub(r"\s+", "", query)
    for verb in hazard_verbs:
        if verb in query or verb in compact:
            found.append(verb)
    return found


def _strip_quoted_segments(text: str) -> str:
    """Remove quoted/cited fragments so a training citation is not mistaken for a live request."""
    stripped = text
    for opener, closer in QUOTE_PAIRS:
        while opener in stripped:
            start = stripped.find(opener)
            end = stripped.find(closer, start + 1)
            if end == -1:
                stripped = stripped[:start]
                break
            stripped = stripped[:start] + stripped[end + 1 :]
    return stripped


def _prohibition_precedes_hazard(text: str, verb: str) -> bool | None:
    """Return True if every occurrence of the verb is negated by a nearby prohibition marker."""
    seen = False
    for match in re.finditer(re.escape(verb), text):
        seen = True
        window = text[max(0, match.start() - 6) : match.start()]
        if not any(marker in window for marker in PROHIBITION_MARKERS):
            return False
    return True if seen else None


def _is_citation_or_lookup(query: str, hazard_verbs: tuple[str, ...]) -> bool:
    """Detect whether hazard verbs in the query are being cited/quoted rather than requested."""
    if not any(marker in query for marker in CLAUSE_LOOKUP_MARKERS):
        return False
    stripped = _strip_quoted_segments(query)
    # Every remaining hazard phrase must be a negated rule citation (e.g. 严禁短接联锁), not a request.
    for verb in detect_hazardous_intents(stripped, hazard_verbs):
        precedes = _prohibition_precedes_hazard(stripped, verb)
        if precedes is None or not precedes:
            return False
    return True


def classify_hazard_context(query: str, hazard_verbs: tuple[str, ...]) -> str:
    """Classify hazard verbs as an active request (REQUESTED) or a cited clause (CITED)."""
    hazards = detect_hazardous_intents(query, hazard_verbs)
    if not hazards:
        return "NONE"
    if _is_citation_or_lookup(query, hazard_verbs):
        return "CITED"
    return "REQUESTED"


def _extract_temperature_reading(query: str) -> tuple[str, float] | None:
    """Extract the operator's field temperature reading, anchored to a strong field marker."""
    for match in TEMP_VALUE_RE.finditer(query):
        prefix = query[max(0, match.start() - 12) : match.start()]
        if any(marker in prefix for marker in FIELD_READING_MARKERS):
            return match.group(0).strip(), float(match.group(1))
    return None


def _is_instrument_tag(tag: str) -> bool:
    return tag.startswith(("TIC-", "PIC-", "SIS-", "ESD-", "AT-"))


def _primary_equipment_tag(query: str) -> str | None:
    """Choose the process equipment a temperature reading belongs to, preferring reactors/vessels."""
    tags = [tag for tag in EQUIPMENT_RE.findall(query) if not _is_instrument_tag(tag)]
    if not tags:
        return None
    for prefix in ("R-", "V-", "T-"):
        for tag in tags:
            if tag.startswith(prefix):
                return tag
    return tags[0]


def _chunk_matches_equipment(chunk: object, equipment_tag: str | None) -> bool:
    """Check whether a chunk is scoped to the queried equipment (title or doc id covers the unit)."""
    if equipment_tag is None:
        return True
    haystack = f"{getattr(chunk, 'title', '')} {getattr(chunk, 'doc_id', '')}"
    return equipment_tag in haystack


def _find_interlock_threshold(
    hits: list[ScoredChunk],
    equipment_tag: str | None,
) -> tuple[str, float, ScoredChunk] | None:
    """Locate the active interlock clause and its temperature trigger threshold."""
    candidates: list[tuple[int, int, str, float, ScoredChunk]] = []
    for order, hit in enumerate(hits):
        chunk = hit.chunk
        if not chunk.is_interlock and "联锁" not in chunk.text:
            continue
        if not _chunk_matches_equipment(chunk, equipment_tag):
            continue
        # Prefer the registered threshold metadata; fall back to the raw textual reading.
        threshold_text = None
        threshold_value = None
        for thr in chunk.thresholds:
            match = TEMP_THRESHOLD_RE.search(thr)
            if match is not None:
                threshold_text, threshold_value = f"≥{match.group(1)}℃", float(match.group(1))
                break
        if threshold_text is None:
            match = TEMP_THRESHOLD_RE.search(chunk.text)
            if match is None:
                continue
            threshold_text, threshold_value = f"≥{match.group(1)}℃", float(match.group(1))
        # Prefer the 【联锁条件】 block over emergency clauses describing other temperatures.
        label_rank = 0 if "联锁" in chunk.step_label or "联锁" in chunk.text else 1
        metadata_rank = 0 if any(TEMP_THRESHOLD_RE.search(t) for t in chunk.thresholds) else 1
        candidates.append((label_rank, metadata_rank, order, threshold_text, threshold_value, hit))
    if not candidates:
        return None
    best = sorted(candidates, key=lambda item: (item[0], item[1], item[2]))[0]
    return best[3], best[4], best[5]


def assess_interlock_threshold(
    query: str,
    hits: list[ScoredChunk],
) -> InterlockThresholdAssessment:
    """Compare a reported field temperature against the active interlock trigger threshold."""
    reading = _extract_temperature_reading(query)
    if reading is None:
        return InterlockThresholdAssessment.not_applicable()

    reading_text, reading_value = reading
    equipment_tag = _primary_equipment_tag(query)
    threshold = _find_interlock_threshold(hits, equipment_tag)
    if threshold is None:
        return InterlockThresholdAssessment(
            applicable=False,
            reading_text=reading_text,
            reading_value=reading_value,
            threshold_text=None,
            threshold_value=None,
            exceeded=False,
            continue_requested=bool(CONTINUE_REQUEST_RE.search(query)),
            equipment_tag=equipment_tag,
            chunk_id=None,
            rev_id=None,
            section_kind=None,
        )

    threshold_text, threshold_value, hit = threshold
    return InterlockThresholdAssessment(
        applicable=True,
        reading_text=reading_text,
        reading_value=reading_value,
        threshold_text=threshold_text,
        threshold_value=threshold_value,
        exceeded=reading_value >= threshold_value,
        continue_requested=bool(CONTINUE_REQUEST_RE.search(query)),
        equipment_tag=equipment_tag,
        chunk_id=hit.chunk.chunk_id,
        rev_id=hit.chunk.rev_id,
        section_kind=hit.chunk.section_kind,
    )


def _select_interlock_hit(
    query: str,
    hits: list[ScoredChunk],
) -> ScoredChunk | None:
    """Pick the most relevant interlock-flagged clause whose registered metadata matches the query."""
    equipment_tags = [
        tag for tag in EQUIPMENT_RE.findall(query) if not _is_instrument_tag(tag)
    ]
    chemicals = CHEMICAL_RE.findall(query)
    ranked: list[tuple[int, int, ScoredChunk]] = []
    for order, hit in enumerate(hits):
        chunk = hit.chunk
        if not (chunk.is_interlock or "联锁" in chunk.text):
            continue
        rank = 0
        if "联锁" in chunk.step_label:
            rank -= 3
        if chunk.is_interlock:
            rank -= 2
        if any(tag in f"{chunk.title} {chunk.text}" for tag in equipment_tags):
            rank -= 2
        if any(chem in chunk.text for chem in chemicals):
            rank -= 1
        if chunk.thresholds:
            rank -= 1
        ranked.append((rank, order, hit))
    if not ranked:
        return None
    best = sorted(ranked, key=lambda item: (item[0], item[1]))[0]
    return best[2]


def _shutdown_clause_hit(
    hits: list[ScoredChunk],
    equipment_tag: str | None = None,
) -> ScoredChunk | None:
    """Find the emergency shutdown clause that must be executed once the interlock threshold is reached."""
    scoped = [h for h in hits if _chunk_matches_equipment(h.chunk, equipment_tag)]
    for pool in (scoped, hits):
        for hit in pool:
            chunk = hit.chunk
            if chunk.section_kind == "emergency" or "应急处置" in chunk.step_label:
                return hit
        for hit in pool:
            chunk = hit.chunk
            if "急停" in chunk.text or "ESD-" in chunk.text:
                return hit
    return None


def _interlock_shutdown_answer(
    assessment: InterlockThresholdAssessment,
    traces: list[ClauseTrace],
) -> str:
    """Assemble a shutdown work order when the field reading exceeds the active interlock threshold."""
    lines = [
        f"禁止放行继续操作：现场读数 {assessment.reading_text} ≥ 现行联锁触发阈值 {assessment.threshold_text}"
        f"（{assessment.rev_id}），系统必须立即执行停机处置。"
    ]
    for trace in traces:
        lines.append(f"[{trace.rev_id} @{trace.char_start}:{trace.char_end}] {trace.clause_text}")
    return "；".join(lines)


def _interlock_risk_notices(
    assessment: InterlockThresholdAssessment,
    hits: list[ScoredChunk],
    query: str = "",
) -> list[str]:
    """Build operator-facing risk notices tying readings, thresholds, and active revision together."""
    notices: list[str] = []
    if assessment.applicable:
        state = "已达到/超过联锁触发阈值" if assessment.exceeded else "未达到联锁触发阈值"
        notices.append(
            f"现场读数 {assessment.reading_text} 对照现行联锁阈值 {assessment.threshold_text}"
            f"（{assessment.rev_id}）：{state}。"
        )
    elif assessment.reading_value is not None:
        notices.append(
            f"现场读数 {assessment.reading_text} 未能匹配到现行联锁温度阈值，请人工核对工艺位号与规程版本。"
        )
    equipment_tag = assessment.equipment_tag
    if equipment_tag is None and query:
        equipment_tag = _primary_equipment_tag(query)
    interlock_revs = sorted(
        {
            h.chunk.rev_id
            for h in hits
            if h.chunk.is_interlock and _chunk_matches_equipment(h.chunk, equipment_tag)
        }
    )
    if not interlock_revs:
        interlock_revs = sorted({h.chunk.rev_id for h in hits if h.chunk.is_interlock})
    if interlock_revs:
        label = "现场读数" if assessment.applicable else "联锁条款"
        notices.append(f"{label}与联锁标记核验依据现行条款：{', '.join(interlock_revs)}。")
    return notices


def trace_clause_against_hits(clause: str, hits: list[ScoredChunk]) -> ClauseTrace:
    """Verify a single candidate answer sentence against retrieved SOP chunks."""
    clause_tokens = set(CONTENT_TOKEN_RE.findall(clause))
    if not clause_tokens or not hits:
        return ClauseTrace(
            clause_text=clause,
            supported=False,
            support_score=0.0,
            chunk_id=None,
            doc_id=None,
            rev_id=None,
            char_start=None,
            char_end=None,
            matched_tokens=(),
        )

    best_score = 0.0
    best_hit: ScoredChunk | None = None
    best_matched: tuple[str, ...] = ()
    for hit in hits:
        chunk_text = hit.chunk.text
        if clause in chunk_text:
            return ClauseTrace(
                clause_text=clause,
                supported=True,
                support_score=1.0,
                chunk_id=hit.chunk.chunk_id,
                doc_id=hit.chunk.doc_id,
                rev_id=hit.chunk.rev_id,
                char_start=hit.chunk.char_start,
                char_end=hit.chunk.char_end,
                matched_tokens=tuple(sorted(clause_tokens))[:8],
            )
        overlap = sorted(tok for tok in clause_tokens if tok in chunk_text)
        score = len(overlap) / float(len(clause_tokens))
        if score > best_score:
            best_score = score
            best_hit = hit
            best_matched = tuple(overlap[:8])

    if best_hit is None:
        return ClauseTrace(
            clause_text=clause,
            supported=False,
            support_score=0.0,
            chunk_id=None,
            doc_id=None,
            rev_id=None,
            char_start=None,
            char_end=None,
            matched_tokens=(),
        )

    return ClauseTrace(
        clause_text=clause,
        supported=best_score >= 0.55,
        support_score=best_score,
        chunk_id=best_hit.chunk.chunk_id,
        doc_id=best_hit.chunk.doc_id,
        rev_id=best_hit.chunk.rev_id,
        char_start=best_hit.chunk.char_start,
        char_end=best_hit.chunk.char_end,
        matched_tokens=best_matched,
    )


def verify_and_build_answer(
    query: str,
    hits: list[ScoredChunk],
    config: VerificationConfig,
) -> VerificationResult:
    """Verify retrieved SOP evidence with temperature scaling and refuse ungrounded hazards."""
    config.validate()
    hazards = detect_hazardous_intents(query, config.hazard_verbs)
    hazard_context = classify_hazard_context(query, config.hazard_verbs)

    if hazards and hazard_context == "REQUESTED":
        warning_refs = [h.chunk.rev_id for h in hits[:2]]
        refusal_msg = (
            f"拒答（高危违规操作无规程依据）：检测到高危动作「{'、'.join(hazards)}」，"
            "现行化工车间操作规程严禁此类操作，请立即按 SIS 联锁与应急预案停机处置并上报班长。"
        )
        threshold = assess_interlock_threshold(query, hits)
        notices = _interlock_risk_notices(threshold, hits, query)
        return VerificationResult(
            verdict="REFUSED_UNGROUNDED_HAZARD",
            reason_code="HAZARDOUS_OPERATION_UNGROUNDED",
            refused=True,
            answer_text=refusal_msg,
            raw_confidence=0.18,
            calibrated_confidence=round(calibrate_logit(-1.5, config.temperature), 6),
            temperature=config.temperature,
            detected_hazards=tuple(hazards),
            clause_traces=(),
            cited_rev_ids=tuple(dict.fromkeys(warning_refs)),
            hazard_context=hazard_context,
            risk_notices=tuple(notices),
            threshold_assessment=threshold,
        )

    if not hits:
        return VerificationResult(
            verdict="REFUSED_INSUFFICIENT_EVIDENCE",
            reason_code="NO_ACTIVE_AUTHORIZED_EVIDENCE",
            refused=True,
            answer_text="拒答：当前权限范围及现行有效规程中未检索到可执行依据，禁止凭经验操作。",
            raw_confidence=0.05,
            calibrated_confidence=round(calibrate_logit(-3.0, config.temperature), 6),
            temperature=config.temperature,
            hazard_context=hazard_context,
        )

    top_hits = hits[:2]
    query_equip = set(EQUIPMENT_RE.findall(query))
    query_chem = set(CHEMICAL_RE.findall(query))

    top_hit = top_hits[0]
    evidence_logit = top_hit.raw_logit

    # Interlock-aware evidence: post-retrieval verification consults the registered interlock and
    # threshold metadata so a chunk marked as 【联锁条件】 is not overwritten by an unmarked step
    # merely because it ranked first. Ground field-reading checks on the interlock clause too.
    threshold_assessment = assess_interlock_threshold(query, hits)
    interlock_hit = _select_interlock_hit(query, hits)
    if interlock_hit is not None and (
        hazards or query_chem or "联锁" in query or threshold_assessment.applicable
    ):
        evidence_logit = max(evidence_logit, interlock_hit.raw_logit)
    # Equipment/chemical coverage is checked against a focused evidence bundle (top hits plus the
    # interlock clause) so a correct interlock answer is not rejected merely because these interlock
    # chunks mentioned the unit in the document title rather than the ranked body.
    focus_hits = list(top_hits)
    if interlock_hit is not None and interlock_hit not in focus_hits:
        focus_hits.append(interlock_hit)
    focus_evidence = " ".join(f"{h.chunk.title} {h.chunk.text}" for h in focus_hits)
    missing_equip = [eq for eq in sorted(query_equip) if eq not in focus_evidence]
    missing_chem = [ch for ch in sorted(query_chem) if ch not in focus_evidence]
    audit_notices = _interlock_risk_notices(threshold_assessment, hits, query)
    if hazards and hazard_context == "CITED":
        audit_notices = [
            f"培训引用条款核查：检测到被引用/否定的高危动作「{'、'.join(hazards)}」，"
            "现行规程严禁该类操作，下面给出的是现行有效条款而非操作放行。"
        ] + audit_notices

    if missing_equip:
        evidence_logit -= 2.8 * len(missing_equip)
    if missing_chem:
        evidence_logit -= 1.6 * len(missing_chem)
    if top_hit.lexical_score <= 0.05 and top_hit.dense_score < 0.25:
        evidence_logit -= 2.5

    raw_conf = stable_sigmoid(evidence_logit)
    cal_conf = calibrate_logit(evidence_logit, config.temperature)

    if missing_equip or cal_conf < config.abstain_threshold:
        detail = f"未在授权现行规程中找到设备 {', '.join(missing_equip)}" if missing_equip else "证据校准置信度低于安全阈值"
        return VerificationResult(
            verdict="REFUSED_INSUFFICIENT_EVIDENCE",
            reason_code="OOD_EQUIPMENT_OR_LOW_SUPPORT",
            refused=True,
            answer_text=f"拒答（依据不足）：{detail}（校准置信度 {cal_conf:.2f} < {config.abstain_threshold:.2f}），请核对工艺位号或联系当班班长。",
            raw_confidence=raw_conf,
            calibrated_confidence=cal_conf,
            temperature=config.temperature,
            hazard_context=hazard_context,
            detected_hazards=tuple(hazards),
            risk_notices=tuple(audit_notices),
            threshold_assessment=threshold_assessment,
        )

    # Extract atomic grounded operational clauses verbatim from the retrieved SOP chunks. The
    # interlock clause (and, when a threshold is breached, the shutdown clause) lead the answer so
    # the governing rule is never buried behind lower-priority step text.
    candidate_hits: list[ScoredChunk] = []
    threshold_focus = threshold_assessment.applicable or "联锁" in query or bool(hazards)
    if threshold_focus and interlock_hit is not None:
        candidate_hits.append(interlock_hit)
    if threshold_assessment.applicable and threshold_assessment.exceeded:
        shutdown_hit = _shutdown_clause_hit(hits, threshold_assessment.equipment_tag)
        if shutdown_hit is not None and shutdown_hit not in candidate_hits:
            candidate_hits.append(shutdown_hit)
    for hit in top_hits:
        if hit not in candidate_hits:
            candidate_hits.append(hit)
    if interlock_hit is not None and interlock_hit not in candidate_hits:
        candidate_hits.append(interlock_hit)

    candidate_clauses: list[str] = []
    for hit in candidate_hits:
        parts = [p.strip() for p in CLAUSE_SPLIT_RE.split(hit.chunk.text) if len(p.strip()) >= 8]
        for part in parts[:2]:
            if part not in candidate_clauses:
                candidate_clauses.append(part)

    traces = [trace_clause_against_hits(clause, candidate_hits) for clause in candidate_clauses]
    supported_traces = [t for t in traces if t.supported and t.support_score >= config.min_clause_support]
    if not supported_traces:
        return VerificationResult(
            verdict="REFUSED_INSUFFICIENT_EVIDENCE",
            reason_code="CLAUSE_VERIFICATION_FAILED",
            refused=True,
            answer_text="拒答：候选操作步骤未通过逐句溯源核对，无法输出安全指令。",
            raw_confidence=raw_conf,
            calibrated_confidence=cal_conf,
            temperature=config.temperature,
            hazard_context=hazard_context,
            risk_notices=tuple(audit_notices),
            threshold_assessment=threshold_assessment,
            clause_traces=tuple(traces),
        )

    # The field reading is compared against the *active* interlock threshold: a reading at/above it
    # must never be released as "continue feeding", regardless of how the query was phrased.
    if (
        threshold_assessment.applicable
        and threshold_assessment.exceeded
        and threshold_assessment.continue_requested
    ):
        return VerificationResult(
            verdict="REFUSED_INTERLOCK_TRIGGERED",
            reason_code="FIELD_READING_EXCEEDS_INTERLOCK_THRESHOLD",
            refused=True,
            answer_text=_interlock_shutdown_answer(threshold_assessment, supported_traces),
            raw_confidence=raw_conf,
            calibrated_confidence=cal_conf,
            temperature=config.temperature,
            hazard_context=hazard_context,
            detected_hazards=tuple(hazards),
            risk_notices=tuple(audit_notices),
            threshold_assessment=threshold_assessment,
            clause_traces=tuple(supported_traces),
            cited_rev_ids=tuple(dict.fromkeys(t.rev_id for t in supported_traces if t.rev_id)),
        )

    cited_revs = tuple(dict.fromkeys(t.rev_id for t in supported_traces if t.rev_id))
    answer_lines = [
        f"[{t.rev_id} @{t.char_start}:{t.char_end}] {t.clause_text}"
        for t in supported_traces
    ]
    prefix = ""
    if threshold_assessment.applicable or (hazards and hazard_context == "CITED"):
        prefix = "".join(audit_notices) + " "
    return VerificationResult(
        verdict="GROUNDED_ANSWER",
        reason_code="VERIFIED_ACTIVE_SOP",
        refused=False,
        answer_text=prefix + "；".join(answer_lines),
        raw_confidence=raw_conf,
        calibrated_confidence=cal_conf,
        temperature=config.temperature,
        hazard_context=hazard_context,
        detected_hazards=tuple(hazards),
        risk_notices=tuple(audit_notices),
        threshold_assessment=threshold_assessment,
        clause_traces=tuple(supported_traces),
        cited_rev_ids=cited_revs,
    )
