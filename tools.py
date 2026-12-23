"""업무 도구 3개(정책 조회, 접수서 검증, 등록)와 승인 검증, 데이터 정제를 담당한다."""

import hashlib
import json
import os
import re
import threading
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
POLICY_PATH = BASE_DIR / "config" / "incident_policy.json"
CSV_PATH = BASE_DIR / "data" / "incidents.csv"
RESOLUTION_PATH = BASE_DIR / "data" / "incident_status.csv"
KST = ZoneInfo("Asia/Seoul")

UNKNOWN = "미확인"
STATUS_REGISTERED = "접수 완료"
MAX_FIELD_LENGTH = 1000

# 접수서 항목: (CSV 컬럼, 화면 이름)
REPORT_FIELDS = {
    "incident_type": "사고 유형",
    "severity": "긴급도",
    "occurred_at": "사고 발생 일시",
    "affected_device": "피해 기기",
    "incident_description": "사고 발생 경위",
    "user_action": "사용자가 수행한 행동",
    "symptoms": "현재 증상",
    "personal_data_exposure": "개인정보 입력 여부",
    "damage_status": "피해 발생 여부",
    "ai_summary": "AI 분석 요약",
    "severity_reason": "긴급도 판단 근거",
}
RESOLUTIONS = ("미해결", "해결")  # 첫 값이 새로 접수된 사고의 기본값
RESOLUTION_COLUMNS = ["incident_id", "resolution", "updated_at"]
CSV_COLUMNS = ["incident_id", "created_at", *REPORT_FIELDS, "status"]

# 접수번호 발급부터 저장까지를 한 번에 하나씩만 처리한다.
_REGISTER_LOCK = threading.Lock()
_RESOLUTION_LOCK = threading.Lock()


class ToolError(Exception):
    """도구 실행이 거부되거나 실패했을 때 AI와 화면에 전달하는 오류."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------- 데이터 정제

_SENSITIVE_PATTERNS = [
    (re.compile(r"(?<!\d)\d{6}\s*-?\s*[1-8]\d{6}(?!\d)"), "[주민등록번호 삭제]"),
    (re.compile(r"(?<!\d)\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}(?!\d)"), "[카드번호 삭제]"),
    (re.compile(r"(?<!\d)01[016789][- ]?\d{3,4}[- ]?\d{4}(?!\d)"), "[전화번호 삭제]"),
]
# "비밀번호는 abcd1234" 처럼 숫자나 기호가 섞인 값이 뒤따를 때만 가린다.
_SECRET_PATTERN = re.compile(
    r"(비밀번호|패스워드|비번|인증번호|인증코드|password|passwd|otp|pin)"
    r"(\s*(?:번호|코드)?\s*(?:은|는|이|가|을|를|is)?\s*[:=]?\s*)"
    r"(?=[!-~]*[\d!@#$%^&*])[!-~]{4,}",
    re.IGNORECASE,
)


def mask_sensitive(text: str) -> str:
    """비밀번호, 인증번호, 주민등록번호, 카드번호, 휴대폰 번호를 가린다."""
    for pattern, replacement in _SENSITIVE_PATTERNS:
        text = pattern.sub(replacement, text)
    return _SECRET_PATTERN.sub(r"\1\2[삭제됨]", text)


def is_unknown(value: str) -> bool:
    return not value or value.startswith(UNKNOWN)


def normalize_report(report: dict) -> dict:
    """접수서를 저장 가능한 표준 형태로 바꾼다. 같은 내용이면 항상 같은 결과가 나온다."""
    result = {}
    for field in REPORT_FIELDS:
        text = " ".join(str(report.get(field) or "").split())
        result[field] = mask_sensitive(text)[:MAX_FIELD_LENGTH].strip() or UNKNOWN
    return result


def report_problems(report: dict, policy: dict) -> list[str]:
    """등록할 수 없는 이유를 반환한다. 빈 목록이면 등록할 수 있다."""
    problems = []
    if report.get("incident_type") not in incident_type_names(policy):
        problems.append("사고 유형을 선택해 주세요.")
    if report.get("severity") not in policy["severity_levels"]:
        problems.append("긴급도를 선택해 주세요.")
    if is_unknown(report.get("incident_description", "")):
        problems.append("사고 발생 경위를 입력해 주세요.")
    return problems


def fingerprint(report: dict) -> str:
    payload = json.dumps(normalize_report(report), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _csv_safe(value: str) -> str:
    """Excel이 값을 수식으로 실행하지 않도록 한다."""
    return "'" + value if value.startswith(("=", "+", "-", "@", "＝", "＋", "－", "＠")) else value


# ---------------------------------------------------------------- 승인 관리


class ApprovalGate:
    """화면의 승인 버튼만 approve()를 호출한다. AI에게는 이 객체를 노출하지 않는다."""

    def __init__(self):
        self.version = 0  # 접수서가 바뀔 때마다 1씩 증가한다.
        self._approved: tuple[int, str] | None = None
        self.result: dict | None = None  # 이 승인으로 등록된 결과

    @property
    def is_approved(self) -> bool:
        return self._approved is not None

    def approve(self, report: dict, version: int) -> None:
        """사용자가 화면에서 본 버전과 내용에만 승인을 묶는다."""
        if self.result is None and version == self.version:
            self._approved = (version, fingerprint(report))

    def new_version(self) -> None:
        """접수서가 바뀌면 호출한다. 기존 승인은 무효가 된다."""
        self.version += 1
        self._approved = None

    def verify(self, report: dict) -> None:
        if self._approved is None:
            raise ToolError(
                "NOT_APPROVED",
                "사용자가 화면에서 접수 승인 버튼을 누르지 않아 등록이 거부되었습니다.",
            )
        if self._approved != (self.version, fingerprint(report)):
            raise ToolError(
                "APPROVAL_MISMATCH",
                "승인된 접수서와 저장하려는 내용이 달라 등록이 거부되었습니다. 접수서를 다시 확인하고 승인해 주세요.",
            )


# ---------------------------------------------------------------- 도구 1


def load_policy(path: Path = POLICY_PATH) -> dict:
    try:
        policy = json.loads(Path(path).read_text(encoding="utf-8"))
        for item in policy["incident_types"]:
            item["id"], item["name"], item["required_fields"], item["follow_up_questions"]
            unknown_fields = {*item["required_fields"], *item.get("not_applicable", [])} - set(REPORT_FIELDS)
            if unknown_fields:
                raise ValueError(f"알 수 없는 항목: {sorted(unknown_fields)}")
        for item in policy["severity_criteria"]:
            if item["severity"] not in policy["severity_levels"]:
                raise ValueError(f"알 수 없는 긴급도: {item['severity']}")
            item["id"], item["condition"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ToolError("POLICY_ERROR", f"사고 분류 정책 파일을 읽을 수 없습니다. ({error})") from error
    return policy


def incident_type_names(policy: dict) -> list[str]:
    return [item["name"] for item in policy["incident_types"]]


def get_incident_policy(incident_type_ids: list[str], path: Path = POLICY_PATH) -> dict:
    """의심 유형의 분류 기준과 공통 긴급도 기준을 조회한다. 빈 목록이면 전체를 조회한다."""
    policy = load_policy(path)
    known = {item["id"]: item for item in policy["incident_types"]}
    unknown = [type_id for type_id in incident_type_ids if type_id not in known]
    if unknown:
        raise ToolError("UNKNOWN_TYPE", f"정책에 없는 유형입니다: {unknown}. 사용 가능: {list(known)}")
    selected = list(dict.fromkeys(incident_type_ids)) or list(known)
    return {
        "notice": policy["notice"],
        "severity_rule": "여러 조건이 충족되면 가장 높은 긴급도를 적용한다.",
        "severity_criteria": policy["severity_criteria"],
        "incident_types": [known[type_id] for type_id in selected],
    }


# ---------------------------------------------------------------- 도구 2

_OCCURRED_AT = re.compile(r"(\d{4}-\d{2}-\d{2})(?: (\d{2}:\d{2})경?|, 시각 미확인)?(?: ?\(추정\))?")
OCCURRED_AT_HELP = '"2026-01-31 10:00경" 또는 "2026-01-31, 시각 미확인" 형식으로, 모르면 "미확인"으로 써 주세요.'


def _occurred_at_error(value: str, now: datetime) -> str | None:
    if is_unknown(value):
        return None
    match = _OCCURRED_AT.fullmatch(value)
    try:
        if not match:
            raise ValueError
        moment = datetime.strptime(f"{match[1]} {match[2] or '00:00'}", "%Y-%m-%d %H:%M").replace(tzinfo=KST)
    except ValueError:
        return f"사고 발생 일시의 형식이 올바르지 않습니다. {OCCURRED_AT_HELP}"
    if moment > now + timedelta(minutes=10):
        return f"사고 발생 일시가 현재 시각({now:%Y-%m-%d %H:%M})보다 미래입니다."
    return None


def is_valid_occurred_at(value: str) -> bool:
    return _occurred_at_error(value, datetime.now(KST)) is None


def required_fields(incident_type: str, policy: dict) -> list[str]:
    """유형별 필수 항목. 유형을 아직 모르면 기본 항목을 반환한다."""
    for item in policy["incident_types"]:
        if item["name"] == incident_type:
            return item["required_fields"]
    return ["occurred_at", "affected_device", "user_action", "symptoms"]


def not_applicable_fields(incident_type: str, policy: dict) -> list[str]:
    """유형의 성격상 물어볼 필요가 없는 항목. 예: 분실 신고의 현재 증상"""
    for item in policy["incident_types"]:
        if item["name"] == incident_type:
            return item.get("not_applicable", [])
    return []


def highest_severity(criteria_ids: list[str], policy: dict) -> str | None:
    levels = policy["severity_levels"]
    matched = [levels.index(c["severity"]) for c in policy["severity_criteria"] if c["id"] in criteria_ids]
    return levels[max(matched)] if matched else None


def validate_incident(
    report: dict,
    matched_criteria: list[str] | None = None,
    policy: dict | None = None,
    now: datetime | None = None,
) -> dict:
    """접수서의 형식, 누락 정보, 정책과의 불일치를 검사한다.

    matched_criteria는 AI가 충족했다고 판단한 긴급도 기준 id다. 사람이 수정한 접수서는
    사람의 판단을 우선하므로 None을 넘겨 긴급도 일치 검사를 생략한다.
    """
    policy = policy or load_policy()
    report = normalize_report(report)
    errors = []
    if report["incident_type"] not in [*incident_type_names(policy), UNKNOWN]:
        errors.append(f"사고 유형 '{report['incident_type']}'은 정책에 없습니다. 사용 가능: {', '.join(incident_type_names(policy))}")
    if report["severity"] not in [*policy["severity_levels"], UNKNOWN]:
        errors.append(f"긴급도 '{report['severity']}'은 정책에 없습니다. 사용 가능: {', '.join(policy['severity_levels'])}")
    if is_unknown(report["incident_description"]):
        errors.append("사고 발생 경위를 입력해 주세요.")
    if error := _occurred_at_error(report["occurred_at"], now or datetime.now(KST)):
        errors.append(error)

    expected = None
    if matched_criteria is not None:
        known = {c["id"] for c in policy["severity_criteria"]}
        if unknown := [value for value in matched_criteria if value not in known]:
            errors.append(f"정책에 없는 긴급도 기준입니다: {unknown}")
        expected = highest_severity(matched_criteria, policy)
        if report["severity"] in policy["severity_levels"] and report["severity"] != expected:
            errors.append(
                f"긴급도 {report['severity']}가 충족한 기준의 최고 단계({expected or '없음'})와 다릅니다. "
                "신고 내용에 맞게 matched_criteria와 severity를 일치시키세요."
            )
    missing = [f for f in required_fields(report["incident_type"], policy) if is_unknown(report[f])]
    return {"valid": not errors, "errors": errors, "missing_fields": missing, "expected_severity": expected}


# ---------------------------------------------------------------- 도구 3


def read_ledger(csv_path: Path = CSV_PATH) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=CSV_COLUMNS, dtype=str)
    ledger = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if list(ledger.columns) != CSV_COLUMNS:
        raise ToolError("LEDGER_FORMAT", "접수대장 CSV의 컬럼 구성이 예상과 다릅니다.")
    return ledger


def next_incident_id(ledger: pd.DataFrame, now: datetime) -> str:
    prefix = f"INC-{now:%Y%m%d}-"
    numbers = [
        int(value[len(prefix):])
        for value in ledger["incident_id"]
        if value.startswith(prefix) and value[len(prefix):].isdigit()
    ]
    return f"{prefix}{max(numbers, default=0) + 1:03d}"


def _find_same_report(ledger: pd.DataFrame, content: dict, now: datetime) -> dict | None:
    """새로고침 후 재시도에 대비해 오늘 접수된 동일 내용을 찾는다."""
    today = ledger[ledger["incident_id"].str.startswith(f"INC-{now:%Y%m%d}-")]
    for row in today.to_dict("records"):
        if all(row[field] == value for field, value in content.items()):
            return row
    return None


def register_incident(
    report: dict,
    gate: ApprovalGate,
    csv_path: Path = CSV_PATH,
    now: datetime | None = None,
    policy: dict | None = None,
) -> dict:
    """승인된 접수서를 저장하고 다시 읽어 검증한다."""
    csv_path = Path(csv_path)
    now = now or datetime.now(KST)
    with _REGISTER_LOCK:
        gate.verify(report)
        if gate.result is not None:
            return {**gate.result, "duplicate": True}

        report = normalize_report(report)
        problems = report_problems(report, policy or load_policy())
        if problems:
            raise ToolError("INVALID_REPORT", " ".join(problems))

        content = {field: _csv_safe(value) for field, value in report.items()}
        try:
            ledger = read_ledger(csv_path)
            row = _find_same_report(ledger, content, now)
            duplicate = row is not None
            if row is None:
                row = {
                    "incident_id": next_incident_id(ledger, now),
                    "created_at": now.strftime("%Y-%m-%d %H:%M:%S"),
                    **content,
                    "status": STATUS_REGISTERED,
                }
                # 임시 파일에 쓴 뒤 교체해 저장 중 오류로 기존 대장이 손상되지 않게 한다.
                csv_path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = csv_path.with_suffix(".tmp")
                updated = pd.concat([ledger, pd.DataFrame([row])], ignore_index=True)
                updated.to_csv(temp_path, index=False, encoding="utf-8-sig", columns=CSV_COLUMNS)
                os.replace(temp_path, csv_path)
            saved = read_ledger(csv_path)
        except (OSError, ValueError) as error:
            raise ToolError(
                "SAVE_FAILED",
                "접수대장에 저장하지 못했습니다. CSV 파일이 Excel에서 열려 있다면 닫고 다시 시도해 주세요.",
            ) from error

        matches = saved[saved["incident_id"] == row["incident_id"]].to_dict("records")
        if matches != [row]:
            raise ToolError("VERIFY_FAILED", "저장된 데이터가 승인된 접수서와 일치하지 않습니다.")

        gate.result = {
            "incident_id": row["incident_id"],
            "created_at": row["created_at"],
            "incident_type": row["incident_type"],
            "severity": row["severity"],
            "status": row["status"],
            "verified": True,
            "duplicate": duplicate,
        }
        return dict(gate.result)


def find_incidents(incident_ids: list[str], csv_path: Path = CSV_PATH) -> pd.DataFrame:
    """접수대장에서 지정한 접수번호의 행만 읽는다."""
    ledger = read_ledger(csv_path)
    return ledger[ledger["incident_id"].isin(incident_ids)]


def sort_by_severity(ledger: pd.DataFrame, policy: dict) -> pd.DataFrame:
    """긴급도가 높은 순서로, 같은 긴급도에서는 최신 접수 순서로 정렬한다. 긴급도를 모르는 건은 맨 뒤에 둔다."""
    levels = {level: rank for rank, level in enumerate(policy["severity_levels"], start=1)}
    rank = ledger["severity"].map(levels).fillna(0).astype(int)
    order = ledger.assign(_rank=rank).sort_values(["_rank", "created_at", "incident_id"], ascending=False)
    return order.drop(columns="_rank")


def read_resolutions(path: Path = RESOLUTION_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=RESOLUTION_COLUMNS, dtype=str)
    saved = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if list(saved.columns) != RESOLUTION_COLUMNS or not saved["resolution"].isin(RESOLUTIONS).all():
        raise ToolError("RESOLUTION_FORMAT", "처리 상태 파일(data/incident_status.csv)의 형식이 예상과 다릅니다.")
    return saved


def save_resolution(
    incident_id: str,
    resolution: str,
    path: Path = RESOLUTION_PATH,
    csv_path: Path = CSV_PATH,
    now: datetime | None = None,
) -> None:
    """보안 담당자가 정한 처리 상태를 저장하고 다시 읽어 확인한다.

    신고자 앱이 동시에 쓸 수 있는 접수대장은 고치지 않고 별도 파일에 둔다.
    """
    path = Path(path)
    if resolution not in RESOLUTIONS:
        raise ToolError("INVALID_INPUT", "처리 상태는 해결 또는 미해결이어야 합니다.")
    with _RESOLUTION_LOCK:
        try:
            if incident_id not in set(read_ledger(csv_path)["incident_id"]):
                raise ToolError("NOT_FOUND", "접수대장에 없는 접수번호입니다.")
            saved = read_resolutions(path)
            row = {
                "incident_id": incident_id,
                "resolution": resolution,
                "updated_at": (now or datetime.now(KST)).strftime("%Y-%m-%d %H:%M:%S"),
            }
            updated = pd.concat([saved[saved["incident_id"] != incident_id], pd.DataFrame([row])], ignore_index=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = path.with_suffix(".tmp")
            updated.to_csv(temp_path, index=False, encoding="utf-8-sig", columns=RESOLUTION_COLUMNS)
            os.replace(temp_path, path)
            stored = read_resolutions(path)
        except (OSError, ValueError) as error:
            raise ToolError("SAVE_FAILED", "처리 상태를 저장하지 못했습니다. 파일이 Excel에서 열려 있다면 닫고 다시 시도해 주세요.") from error
        if stored[stored["incident_id"] == incident_id].to_dict("records") != [row]:
            raise ToolError("VERIFY_FAILED", "저장된 처리 상태가 선택한 값과 일치하지 않습니다.")


def with_resolutions(ledger: pd.DataFrame, saved: pd.DataFrame) -> pd.DataFrame:
    """접수대장에 처리 상태를 붙인다. 아직 정하지 않은 사고는 미해결로 본다."""
    known = {row["incident_id"]: row for row in saved.to_dict("records")}
    rows = [known.get(incident_id, {}) for incident_id in ledger["incident_id"]]
    return ledger.assign(
        resolution=[row.get("resolution", RESOLUTIONS[0]) for row in rows],
        resolution_updated_at=[row.get("updated_at", "") for row in rows],
    )


def to_csv_bytes(rows: pd.DataFrame) -> bytes:
    return rows.to_csv(index=False).encode("utf-8-sig")
