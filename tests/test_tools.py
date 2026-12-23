"""업무 도구와 승인 검증 테스트. API를 호출하지 않는다."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pytest

import tools
from tools import KST, ApprovalGate, ToolError

NOW = datetime(2026, 12, 23, 10, 30, tzinfo=KST)


def make_report(**changes):
    return {
        "incident_type": "피싱 및 스미싱",
        "severity": "HIGH",
        "occurred_at": "2026-12-23 10:00경",
        "affected_device": "업무용 휴대폰",
        "incident_description": "택배 문자의 링크를 클릭한 후 앱이 설치됨",
        "user_action": "링크 클릭",
        "symptoms": "미확인",
        "personal_data_exposure": "입력하지 않음",
        "damage_status": "미확인",
        "ai_summary": "스미싱 의심",
        "severity_reason": "의심스러운 앱이 설치됨",
        **changes,
    }


def register(report, csv_path, now=NOW):
    gate = ApprovalGate()
    gate.approve(report, gate.version)
    return tools.register_incident(report, gate, csv_path, now)


# ---- 정책 조회


def test_policy_has_all_types_and_levels():
    policy = tools.get_incident_policy([])
    assert len(policy["incident_types"]) == 8
    assert {c["severity"] for c in policy["severity_criteria"]} == {"CRITICAL", "HIGH", "MEDIUM", "LOW"}


def test_policy_returns_only_selected_types():
    result = tools.get_incident_policy(["phishing", "malware"])
    assert [item["id"] for item in result["incident_types"]] == ["phishing", "malware"]


def test_policy_can_be_extended_without_code_change(tmp_path):
    policy = json.loads(tools.POLICY_PATH.read_text(encoding="utf-8"))
    policy["incident_types"].append(
        {"id": "ddos", "name": "서비스 거부 의심", "description": "", "indicators": [], "required_fields": ["symptoms"], "follow_up_questions": []}
    )
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy, ensure_ascii=False), encoding="utf-8")
    assert tools.get_incident_policy(["ddos"], path)["incident_types"][0]["name"] == "서비스 거부 의심"


def test_policy_errors(tmp_path):
    with pytest.raises(ToolError, match="정책에 없는 유형"):
        tools.get_incident_policy(["nope"])
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ToolError, match="정책 파일"):
        tools.load_policy(broken)


# ---- 접수서 검증


def validate(criteria=("H1",), **changes):
    return tools.validate_incident(make_report(**changes), criteria and list(criteria), now=NOW)


def test_validate_accepts_good_report_and_lists_missing_fields():
    result = validate(personal_data_exposure="미확인")
    assert result["valid"] and result["missing_fields"] == ["personal_data_exposure"]


@pytest.mark.parametrize("value", ["미확인", "2026-12-23 10:00경", "2026-12-22", "2026-12-22, 시각 미확인", "2026-12-22 09:00 (추정)"])
def test_validate_accepts_date_formats(value):
    assert validate(occurred_at=value)["valid"]


@pytest.mark.parametrize("value", ["오늘 오전", "2026-13-40 10:00", "2026-12-24 10:00"])
def test_validate_rejects_bad_or_future_dates(value):
    assert "발생 일시" in validate(occurred_at=value)["errors"][0]


def test_validate_rejects_values_outside_policy():
    assert "사고 유형" in validate(incident_type="해킹")["errors"][0]
    assert "긴급도" in validate(severity="URGENT")["errors"][0]
    assert "기준" in validate(criteria=["Z9", "H1"])["errors"][0]


def test_validate_detects_severity_that_contradicts_policy():
    result = validate(criteria=["L1", "H1"], severity="LOW")
    assert not result["valid"] and result["expected_severity"] == "HIGH"
    assert validate(criteria=None, severity="LOW")["valid"]  # 사람이 수정한 접수서는 사람의 판단을 우선


# ---- 정상 접수


def test_register_saves_and_verifies(csv_path):
    result = register(make_report(), csv_path)
    assert result["incident_id"] == "INC-20261223-001"
    assert result["verified"] and not result["duplicate"]
    ledger = tools.read_ledger(csv_path)
    assert list(ledger.columns) == tools.CSV_COLUMNS
    row = ledger.iloc[0]
    assert row["created_at"] == "2026-12-23 10:30:00"
    assert row["status"] == "접수 완료"
    assert csv_path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert csv_path.read_bytes().count(b"\xef\xbb\xbf") == 1


def test_ids_increase_within_day_and_restart_next_day(csv_path):
    ids = [register(make_report(symptoms=f"증상 {i}"), csv_path)["incident_id"] for i in range(3)]
    ids.append(register(make_report(), csv_path, NOW.replace(day=24))["incident_id"])
    assert ids == ["INC-20261223-001", "INC-20261223-002", "INC-20261223-003", "INC-20261224-001"]


def test_concurrent_registrations_get_unique_ids(csv_path):
    reports = [make_report(symptoms=f"증상 {i}") for i in range(8)]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda r: register(r, csv_path), reports))
    assert len({r["incident_id"] for r in results}) == 8
    assert len(tools.read_ledger(csv_path)) == 8


# ---- 테스트 4, 7. 승인 없이는 저장되지 않음


def test_register_without_approval_is_blocked(csv_path):
    with pytest.raises(ToolError) as error:
        tools.register_incident(make_report(), ApprovalGate(), csv_path, NOW)
    assert error.value.code == "NOT_APPROVED"
    assert not csv_path.exists()


def test_register_with_changed_content_is_blocked(csv_path):
    gate = ApprovalGate()
    gate.approve(make_report(), gate.version)
    with pytest.raises(ToolError) as error:
        tools.register_incident(make_report(severity="LOW"), gate, csv_path, NOW)
    assert error.value.code == "APPROVAL_MISMATCH"
    assert not csv_path.exists()


def test_invalidated_approval_is_blocked(csv_path):
    gate = ApprovalGate()
    gate.approve(make_report(), gate.version)
    gate.new_version()
    with pytest.raises(ToolError):
        tools.register_incident(make_report(), gate, csv_path, NOW)
    assert not csv_path.exists()


# ---- 테스트 5. 중복 등록 방지


def test_same_approval_registers_once(csv_path):
    gate = ApprovalGate()
    gate.approve(make_report(), gate.version)
    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(lambda _: tools.register_incident(make_report(), gate, csv_path, NOW), range(5)))
    assert {r["incident_id"] for r in results} == {"INC-20261223-001"}
    assert sum(not r["duplicate"] for r in results) == 1
    assert len(tools.read_ledger(csv_path)) == 1


def test_same_report_after_refresh_is_not_saved_twice(csv_path):
    first = register(make_report(), csv_path)
    second = register(make_report(), csv_path)  # 새 세션을 뜻하는 새 승인 객체
    assert second["duplicate"] and second["incident_id"] == first["incident_id"]
    assert len(tools.read_ledger(csv_path)) == 1


def test_approval_of_outdated_version_is_ignored(csv_path):
    gate = ApprovalGate()
    shown = gate.version
    gate.new_version()  # 화면에 표시된 뒤 접수서가 바뀐 상황
    gate.approve(make_report(), shown)
    assert not gate.is_approved


# ---- 데이터 보호와 오류


@pytest.mark.parametrize("value", ["=HYPERLINK(1)", "+1", "-1", "@SUM(A1)"])
def test_csv_formula_is_neutralized(csv_path, value):
    register(make_report(symptoms=value), csv_path)
    assert tools.read_ledger(csv_path).iloc[0]["symptoms"] == "'" + value


@pytest.mark.parametrize(
    "text, secret",
    [
        ("비밀번호는 abcd1234 입니다", "abcd1234"),
        ("인증번호 123456을 입력했어요", "123456"),
        ("주민번호 900101-1234567", "1234567"),
        ("카드 1234-5678-9012-3456", "9012"),
        ("연락처 010-1234-5678", "5678"),
    ],
)
def test_sensitive_values_are_masked(text, secret):
    masked = tools.mask_sensitive(text)
    assert secret not in masked and "삭제" in masked
    assert tools.mask_sensitive(masked) == masked


@pytest.mark.parametrize("text", ["비밀번호를 입력했어요", "2026-12-23 10:00에 OTP 앱을 설치", "비밀번호 변경은 안 했어요"])
def test_normal_text_is_not_masked(text):
    assert tools.mask_sensitive(text) == text


def test_report_requires_known_type_and_severity(csv_path):
    with pytest.raises(ToolError) as error:
        register(make_report(severity="미확인"), csv_path)
    assert error.value.code == "INVALID_REPORT"
    assert not csv_path.exists()


def test_save_failure_keeps_ledger_and_allows_retry(csv_path, monkeypatch):
    register(make_report(symptoms="기존"), csv_path)
    before = csv_path.read_bytes()
    gate = ApprovalGate()
    gate.approve(make_report(), gate.version)

    def locked(*_):
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(tools.os, "replace", locked)
        with pytest.raises(ToolError, match="Excel"):
            tools.register_incident(make_report(), gate, csv_path, NOW)
    assert csv_path.read_bytes() == before
    assert tools.register_incident(make_report(), gate, csv_path, NOW)["incident_id"] == "INC-20261223-002"


def test_export_contains_only_requested_incident(csv_path):
    register(make_report(symptoms="첫번째"), csv_path)
    result = register(make_report(symptoms="두번째"), csv_path)
    text = tools.to_csv_bytes(tools.find_incidents([result["incident_id"]], csv_path)).decode("utf-8-sig")
    assert "두번째" in text and "첫번째" not in text
