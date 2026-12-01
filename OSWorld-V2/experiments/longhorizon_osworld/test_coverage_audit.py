from __future__ import annotations

from .coverage_audit import CoverageCandidate, CoverageLedger, CoverageScan, CoverageScanner


def _scan(*items: tuple[str, str]) -> CoverageScan:
    return CoverageScan(
        scope_id="scope",
        candidates=[CoverageCandidate(candidate_id=key, object_type="generic", status=status) for key, status in items],
    )


def test_repair_one_candidate_does_not_complete_before_rescan_stabilizes() -> None:
    ledger = CoverageLedger(scope_id="scope", required_stable_scans=2)
    assert not ledger.apply_scan(_scan(("a", "PASS"), ("b", "FAIL")))['eligible_to_complete']
    ledger.invalidate_after_mutation({"target": "b"})
    # A scan of only the repaired object is not a valid full-scope completion.
    decision = ledger.apply_scan(_scan(("b", "PASS")))
    assert decision["candidate_ids"] == ["b"]
    assert not decision["eligible_to_complete"]
    decision = ledger.apply_scan(_scan(("a", "PASS"), ("b", "PASS")))
    assert not decision["eligible_to_complete"]
    decision = ledger.apply_scan(_scan(("a", "PASS"), ("b", "PASS")))
    assert decision["eligible_to_complete"]


def test_unknown_and_failed_always_block() -> None:
    ledger = CoverageLedger(scope_id="scope", required_stable_scans=1)
    assert not ledger.apply_scan(_scan(("a", "UNKNOWN")))['eligible_to_complete']
    assert not ledger.apply_scan(_scan(("a", "FAIL")))['eligible_to_complete']


def test_candidate_set_change_resets_stability() -> None:
    ledger = CoverageLedger(scope_id="scope", required_stable_scans=2)
    assert not ledger.apply_scan(_scan(("a", "PASS")))['eligible_to_complete']
    assert ledger.apply_scan(_scan(("a", "PASS")))['eligible_to_complete']
    assert not ledger.apply_scan(_scan(("a", "PASS"), ("b", "PASS")))['eligible_to_complete']


def test_visual_report_parser_keeps_unknown_conservative() -> None:
    report = """
COVERAGE_SCOPE_ID=scope
COVERAGE_SCAN_STATUS=OK
COVERAGE_CANDIDATES=[{"id":"a","type":"control","status":"PASS","bbox":[1,2,3,4]}, {"id":"b","type":"control","status":"无法确认","evidence":"遮挡"}]
COVERAGE_EVIDENCE=当前截图可见一个通过对象，另一个被遮挡。
"""
    scan = CoverageScanner.from_report(report, scope_id="scope")
    assert [item.candidate_id for item in scan.candidates] == ["a", "b"]
    assert scan.candidates[1].status == "UNKNOWN"


def test_uncertain_scanner_cannot_release_even_when_candidates_say_pass() -> None:
    ledger = CoverageLedger(scope_id="scope", required_stable_scans=1)
    decision = ledger.apply_scan(CoverageScan(
        scope_id="scope",
        scanner_status="UNCERTAIN",
        candidates=[CoverageCandidate(candidate_id="a", object_type="control", status="PASS")],
    ))
    assert not decision["eligible_to_complete"]
