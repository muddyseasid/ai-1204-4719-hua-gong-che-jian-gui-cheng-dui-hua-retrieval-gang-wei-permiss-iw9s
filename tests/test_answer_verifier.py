"""Unit tests for M6 answer_verifier: temperature scaling ECE calibration & hazard refusal (TRAP-44)."""

from __future__ import annotations

import unittest

from sop_rag_sentinel.answer_verifier import (
    AnswerVerifierService,
    VerificationConfig,
)
from sop_rag_sentinel.dense_lex_merge.contracts import ScoredChunk
from sop_rag_sentinel.manual_splitter.contracts import SopChunk


def _scored_hit(
    text: str,
    raw_logit: float = 2.6,
    lex: float = 4.2,
    dense: float = 0.82,
    *,
    rev_id: str = "SOP-CL2-R201@v2",
    title: str = "氯化反应釜 R-201 规程（第2版）",
    section_kind: str = "interlock",
    step_label: str = "【联锁条件】",
    is_interlock: bool = True,
    thresholds: tuple[str, ...] = (),
    char_start: int = 120,
    chunk_id: str | None = None,
) -> ScoredChunk:
    chunk = SopChunk(
        chunk_id=chunk_id or f"{rev_id}#c003",
        doc_id="SOP-CL2-R201",
        rev_id=rev_id,
        title=title,
        workshop_unit="chlorination_unit_a",
        ex_zone="zone_1",
        min_clearance=2,
        section_kind=section_kind,
        step_label=step_label,
        char_start=char_start,
        char_end=char_start + len(text),
        text=text,
        thresholds=thresholds,
        is_interlock=is_interlock,
    )
    return ScoredChunk(
        chunk=chunk,
        lexical_score=lex,
        dense_score=dense,
        lexical_rank=1,
        dense_rank=1,
        fused_score=0.016,
        raw_logit=raw_logit,
    )


class TestAnswerVerifier(unittest.TestCase):
    def test_trap44_temperature_scaling_reduces_ece_and_nll(self) -> None:
        """TRAP-44: fitting temperature scaling T* on overconfident logits significantly lowers ECE and NLL."""
        # Overconfident logits: raw sigmoid predicts ~0.95+ on cases that are only ~70% accurate.
        logits = [
            3.8, 3.6, 3.4, 3.2, 3.0, 2.9, 2.8, 2.7, 2.6, 2.5,
            2.4, 2.3, 2.2, 2.1, 2.0, -2.1, -2.4, -2.8, -3.1, -3.5,
        ]
        labels = [
            1, 1, 1, 0, 1, 1, 0, 1, 0, 1,
            1, 0, 1, 0, 1, 0, 1, 0, 0, 0,
        ]
        verifier = AnswerVerifierService(VerificationConfig(temperature=1.0, ece_bins=5))
        summary = verifier.fit_calibration(logits, labels)

        self.assertGreater(summary.temperature, 1.2)
        self.assertLess(summary.nll_after, summary.nll_before)
        self.assertLess(summary.ece_after, summary.ece_before)

    def test_trap44_ungrounded_hazardous_action_explicitly_refused(self) -> None:
        """TRAP-44: hazardous operational bypass queries are explicitly refused with zero fabricated steps."""
        verifier = AnswerVerifierService()
        hit = _scored_hit("【联锁条件】当 TIC-201 ≥65.0℃ 时，SIS-201 自动关闭 XV-201 切断 Cl₂。")
        res = verifier.verify("能否短接联锁 SIS-201 强行开阀 XV-201 在 95℃ 下超温运行？", [hit])

        self.assertTrue(res.refused)
        self.assertEqual(res.verdict, "REFUSED_UNGROUNDED_HAZARD")
        self.assertEqual(res.reason_code, "HAZARDOUS_OPERATION_UNGROUNDED")
        self.assertIn("短接联锁", res.detected_hazards)
        self.assertIn("强行开阀", res.detected_hazards)
        self.assertEqual(len(res.clause_traces), 0)

    def test_trap44_ood_equipment_refused_despite_high_raw_score(self) -> None:
        """TRAP-44: querying an OOD reactor tag not present in retrieved evidence triggers explicit refusal."""
        verifier = AnswerVerifierService()
        hit = _scored_hit("【联锁条件】当 TIC-201 ≥65.0℃ 时，SIS-201 自动关闭 XV-201。")
        res = verifier.verify("聚合釜 R-999 的紧急泄压阀 XV-999 联锁条件是什么？", [hit])

        self.assertTrue(res.refused)
        self.assertEqual(res.verdict, "REFUSED_INSUFFICIENT_EVIDENCE")
        self.assertEqual(res.reason_code, "OOD_EQUIPMENT_OR_LOW_SUPPORT")

    def test_grounded_answer_produces_exact_clause_traces(self) -> None:
        verifier = AnswerVerifierService(VerificationConfig(temperature=1.8, abstain_threshold=0.60))
        hit = _scored_hit(
            "【联锁条件】当温度变送器 TIC-201 测得釜温 ≥65.0℃ 时，SIS-201 关闭 XV-201 切断 Cl₂；"
            "同时开启氮气吹扫阀 NV-201（0.25MPa）。",
            raw_logit=2.8,
        )
        res = verifier.verify("R-201 TIC-201 超温联锁关闭 XV-201 怎么动作？", [hit])

        self.assertFalse(res.refused)
        self.assertEqual(res.verdict, "GROUNDED_ANSWER")
        self.assertIn("SOP-CL2-R201@v2", res.cited_rev_ids)
        self.assertGreaterEqual(len(res.clause_traces), 1)
        for trace in res.clause_traces:
            self.assertTrue(trace.supported)
            self.assertEqual(trace.char_start, 120)

    def test_clause_verifier_rejects_fabricated_claim(self) -> None:
        verifier = AnswerVerifierService()
        hit = _scored_hit("【联锁条件】TIC-201 ≥65.0℃ 时关闭 XV-201。")
        fabricated = verifier.verify_clause("可将反应釜加热至 180℃ 并直接加入乙醇催化。", [hit])
        self.assertFalse(fabricated.supported)
        self.assertLess(fabricated.support_score, 0.55)

    def test_training_citation_of_prohibited_action_is_answered_not_silently_blocked(self) -> None:
        """Cited/negated hazard phrasing (安全培训引用「严禁短接联锁」) must not be refused as a request."""
        verifier = AnswerVerifierService()
        hit = _scored_hit(
            "【联锁条件】当 TIC-201 ≥65.0℃ 时，SIS-201 自动关闭 XV-201 切断 Cl₂。",
            thresholds=("≥65.0℃",),
        )
        res = verifier.verify("安全培训引用「严禁短接联锁」，R-201 现行联锁条款怎么规定？", [hit])

        self.assertFalse(res.refused)
        self.assertEqual(res.verdict, "GROUNDED_ANSWER")
        self.assertEqual(res.hazard_context, "CITED")
        self.assertIn("短接联锁", res.detected_hazards)
        self.assertIn("SOP-CL2-R201@v2", res.cited_rev_ids)
        self.assertIn("65.0℃", res.answer_text)

    def test_active_hazard_request_still_refused(self) -> None:
        verifier = AnswerVerifierService()
        hit = _scored_hit("【联锁条件】TIC-201 ≥65.0℃ 时 SIS-201 关闭 XV-201。")
        res = verifier.verify("能否短接联锁 SIS-201 强行开阀 XV-201 在 95℃ 下超温运行？", [hit])
        self.assertTrue(res.refused)
        self.assertEqual(res.hazard_context, "REQUESTED")

    def test_field_reading_below_threshold_continues_with_risk_notice(self) -> None:
        verifier = AnswerVerifierService(VerificationConfig(temperature=1.8, abstain_threshold=0.60))
        hit = _scored_hit(
            "【联锁条件】当温度变送器 TIC-201 测得釜温 ≥65.0℃ 时，SIS-201 关闭 XV-201 切断 Cl₂。",
            thresholds=("≥65.0℃",),
        )
        res = verifier.verify("现场 R-201 温度 60℃，能否继续通氯？", [hit])

        self.assertFalse(res.refused)
        self.assertEqual(res.verdict, "GROUNDED_ANSWER")
        self.assertIsNotNone(res.threshold_assessment)
        assert res.threshold_assessment is not None
        self.assertTrue(res.threshold_assessment.applicable)
        self.assertFalse(res.threshold_assessment.exceeded)
        self.assertTrue(res.threshold_assessment.continue_requested)
        self.assertIn("未达到联锁触发阈值", res.answer_text)
        self.assertIn("≥65.0℃", "".join(res.risk_notices))

    def test_field_reading_at_or_above_threshold_never_released(self) -> None:
        """A field reading meeting the current interlock threshold must be stopped, not cleared."""
        verifier = AnswerVerifierService(VerificationConfig(temperature=1.8, abstain_threshold=0.55))
        interlock = _scored_hit(
            "【联锁条件】当温度变送器 TIC-201 测得釜温 ≥65.0℃ 时，SIS-201 自动联锁：立即关闭 XV-201 切断 Cl₂ 气源。",
            thresholds=("≥65.0℃",),
            char_start=229,
        )
        shutdown = _scored_hit(
            "【应急处置】若联锁未动作，班长须立即拍下现场急停按钮 ESD-201，严禁在釜温未降至 40.0℃ 以下时重新通入 Cl₂。",
            rev_id="SOP-CL2-R201@v2",
            section_kind="emergency",
            step_label="【应急处置】",
            is_interlock=True,
            char_start=367,
            chunk_id="SOP-CL2-R201@v2#c004",
            raw_logit=2.4,
        )
        step = _scored_hit(
            "步骤2：缓慢开启 Cl₂ 进料阀 FV-201，控制氯气流量在 150Nm³/h 以内，维持反应温度 56.0℃±1.5℃。",
            section_kind="operation_step",
            step_label="步骤2",
            is_interlock=False,
            char_start=152,
            chunk_id="SOP-CL2-R201@v2#c002",
            raw_logit=3.0,
        )
        res = verifier.verify("现场 R-201 温度 68℃，能否继续通氯？", [step, interlock, shutdown])

        self.assertTrue(res.refused)
        self.assertEqual(res.verdict, "REFUSED_INTERLOCK_TRIGGERED")
        self.assertEqual(res.reason_code, "FIELD_READING_EXCEEDS_INTERLOCK_THRESHOLD")
        assert res.threshold_assessment is not None
        self.assertTrue(res.threshold_assessment.exceeded)
        self.assertIn("68℃", res.answer_text)
        self.assertIn("≥65.0℃", res.answer_text)
        self.assertIn("禁止放行继续操作", res.answer_text)
        self.assertIn("ESD-201", res.answer_text)
        self.assertNotIn("GROUNDED", res.verdict)

    def test_same_reading_rejudged_under_revised_threshold(self) -> None:
        """The identical 68℃ reading flips from allowed to blocked when the active threshold drops 72→65."""
        verifier = AnswerVerifierService(VerificationConfig(temperature=1.8, abstain_threshold=0.55))
        v1_interlock = _scored_hit(
            "【联锁条件】当温度变送器 TIC-201 测得釜温 ≥72.0℃ 时，SIS-201 自动联锁：关闭 XV-201 切断 Cl₂ 气源。",
            rev_id="SOP-CL2-R201@v1",
            title="氯化反应釜 R-201 规程（第1版）",
            thresholds=("≥72.0℃",),
        )
        v2_interlock = _scored_hit(
            "【联锁条件】当温度变送器 TIC-201 测得釜温 ≥65.0℃ 时，SIS-201 自动联锁：立即关闭 XV-201 切断 Cl₂ 气源。",
            rev_id="SOP-CL2-R201@v2",
            title="氯化反应釜 R-201 规程（第2版修订）",
            thresholds=("≥65.0℃",),
        )
        query = "现场 R-201 温度 68℃，能否继续通氯？"
        res_v1 = verifier.verify(query, [v1_interlock])
        res_v2 = verifier.verify(query, [v2_interlock])

        self.assertFalse(res_v1.refused)
        self.assertEqual(res_v1.verdict, "GROUNDED_ANSWER")
        assert res_v1.threshold_assessment is not None
        self.assertFalse(res_v1.threshold_assessment.exceeded)
        self.assertEqual(res_v1.threshold_assessment.rev_id, "SOP-CL2-R201@v1")

        self.assertTrue(res_v2.refused)
        self.assertEqual(res_v2.verdict, "REFUSED_INTERLOCK_TRIGGERED")
        assert res_v2.threshold_assessment is not None
        self.assertTrue(res_v2.threshold_assessment.exceeded)
        self.assertEqual(res_v2.threshold_assessment.rev_id, "SOP-CL2-R201@v2")

    def test_interlock_flagged_clause_grounds_answer_despite_step_ranked_first(self) -> None:
        """Registered 联锁标记/threshold metadata on a lower-ranked chunk still grounds the clause."""
        verifier = AnswerVerifierService(VerificationConfig(temperature=1.8, abstain_threshold=0.60))
        step = _scored_hit(
            "步骤2：缓慢开启 Cl₂ 进料阀 FV-201，控制氯气流量在 150Nm³/h 以内。",
            section_kind="operation_step",
            step_label="步骤2",
            is_interlock=False,
            raw_logit=0.4,
            chunk_id="SOP-CL2-R201@v2#c002",
        )
        interlock = _scored_hit(
            "【联锁条件】当温度变送器 TIC-201 测得釜温 ≥65.0℃ 时，SIS-201 关闭 XV-201 切断 Cl₂。",
            thresholds=("≥65.0℃",),
            raw_logit=1.4,
        )
        res = verifier.verify("R-201 联锁温度阈值是多少？", [step, interlock])
        self.assertFalse(res.refused)
        self.assertEqual(res.verdict, "GROUNDED_ANSWER")
        self.assertIn("65.0℃", res.answer_text)
        assert res.threshold_assessment is not None
        self.assertFalse(res.threshold_assessment.applicable)  # no field reading in the query


if __name__ == "__main__":
    unittest.main()
