"""보안 담당자용 화면. 신고자 화면(app.py)과 다른 포트에서 따로 실행한다.

비밀번호를 확인하기 전에는 접수대장을 읽지 않는다. 처리 상태만 저장할 수 있고 접수 내용은 바꾸지 않는다.
"""

import hashlib
import hmac
import threading
import time
from html import escape

import streamlit as st

import tools
from tools import REPORT_FIELDS, ToolError
from ui import CSS, PAGE_ICON, RESOLUTION_COLORS, badge, row, severity_label

MIN_PASSWORD_LENGTH = 8
MAX_FAILURES = 5
LOCK_SECONDS = 60
ALL = "전체"
TABLE_COLUMNS = {
    "incident_id": "접수번호",
    "created_at": "접수 일시",
    "incident_type": "사고 유형",
    "severity": "긴급도",
    "affected_device": "피해 기기",
    "resolution": "처리 상태",
}


# ---------------------------------------------------------------- 비밀번호 확인


class LoginGuard:
    """연속 실패를 모든 접속에서 함께 세어, 새 창을 열어 계속 시도하는 것을 막는다."""

    def __init__(self):
        self._lock = threading.Lock()
        self._failures = 0
        self._locked_until = 0.0

    def try_login(self, entered: str, expected: str) -> str | None:
        """성공하면 None, 실패하면 안내 문구를 반환한다."""
        with self._lock:
            remaining = self._locked_until - time.monotonic()
            if remaining > 0:
                return f"여러 번 실패해 잠시 잠겼습니다. {int(remaining) + 1}초 뒤에 다시 시도해 주세요."
            if hmac.compare_digest(entered.encode("utf-8"), expected.encode("utf-8")):
                self._failures = 0
                return None
            self._failures += 1
            if self._failures >= MAX_FAILURES:
                self._failures = 0
                self._locked_until = time.monotonic() + LOCK_SECONDS
                return f"{MAX_FAILURES}번 연속 실패해 {LOCK_SECONDS}초 동안 잠깁니다."
            return f"비밀번호가 올바르지 않습니다. ({self._failures}/{MAX_FAILURES})"


@st.cache_resource
def get_guard() -> LoginGuard:
    return LoginGuard()


def load_password() -> str | None:
    try:
        password = str(st.secrets["ADMIN_PASSWORD"])
    except (KeyError, FileNotFoundError):
        return None
    return password if len(password) >= MIN_PASSWORD_LENGTH else None


def render_login() -> None:
    expected = load_password()
    _, center, _ = st.columns([1, 1.2, 1])
    with center:
        if expected is None:
            st.error(
                f"담당자 비밀번호가 설정되지 않아 화면을 열 수 없습니다. `.streamlit/secrets.toml` 파일에 "
                f'`ADMIN_PASSWORD = "{MIN_PASSWORD_LENGTH}자 이상의 비밀번호"`를 추가해 주세요.'
            )
            return
        with st.form("login", clear_on_submit=True):
            st.html('<div class="panel-title">보안 담당자 확인</div>')
            entered = st.text_input("비밀번호", type="password", max_chars=200)
            submitted = st.form_submit_button("확인", type="primary", width="stretch")
        if submitted:
            error = get_guard().try_login(entered, expected)
            if error is None:
                st.session_state.officer = True
                st.rerun()
            st.error(error)


def on_logout() -> None:
    st.session_state.clear()


# ---------------------------------------------------------------- 조회


def render_header(signed_in: bool) -> None:
    left, refresh, logout = st.columns([6, 1.2, 1.2], vertical_alignment="center")
    left.html('<div class="logo">Incident<span>Mate</span></div><div class="tagline">보안 담당자용 접수 조회</div>')
    if signed_in:
        refresh.button("새로고침", key="refresh", width="stretch")  # 화면을 다시 실행하면 접수대장을 새로 읽는다.
        logout.button("로그아웃", key="logout", on_click=on_logout, width="stretch")


def on_save(incident_id: str, widget_key: str) -> None:
    choice = st.session_state.get(widget_key)
    if st.session_state.get("officer") is not True or choice is None:
        return
    try:
        tools.save_resolution(incident_id, choice)
        st.session_state.save_result = (incident_id, True, f"처리 상태를 저장했습니다: {choice}")
    except ToolError as error:
        st.session_state.save_result = (incident_id, False, error.message)


def render_resolution(item: dict) -> None:
    incident_id, current = item["incident_id"], item["resolution"]
    # 저장된 값을 key에 넣어, 다른 창에서 바뀐 상태도 선택 칸에 그대로 나타나게 한다.
    widget_key = f"resolution_{incident_id}_{current}_{item['resolution_updated_at']}"
    with st.container(horizontal=True, vertical_alignment="bottom", key="resolution_row"):
        choice = st.segmented_control("처리 상태", tools.RESOLUTIONS, default=current, key=widget_key)
        st.button(
            "처리 상태 저장", key="save_resolution", type="primary", on_click=on_save, args=(incident_id, widget_key),
            disabled=choice is None or choice == current,
        )
    result = st.session_state.pop("save_result", None)
    if result and result[0] == incident_id:
        (st.success if result[1] else st.error)(result[2])


def render_detail(item: dict) -> None:
    severity, color = severity_label(item["severity"])
    with st.container(border=True, key="report_panel"):
        st.html(
            f'<div class="badges">{badge(item["resolution"], RESOLUTION_COLORS[item["resolution"]])}{badge("긴급도 " + severity, color)}</div>'
            + row("접수번호", item["incident_id"])
            + row("접수 일시", item["created_at"] + " (KST)")
            + (row("상태 변경 일시", item["resolution_updated_at"] + " (KST)") if item["resolution_updated_at"] else "")
            + "".join(row(label, item[field]) for field, label in REPORT_FIELDS.items() if field != "severity")
        )


def render_ledger() -> None:
    try:
        policy = tools.load_policy()
        ledger = tools.with_resolutions(tools.read_ledger(), tools.read_resolutions())
    except ToolError as error:
        st.error(error.message)
        return
    except (OSError, ValueError):
        st.error("접수대장을 읽을 수 없습니다. 파일이 다른 프로그램에서 열려 있는지 확인해 주세요.")
        return

    ledger = tools.sort_by_severity(ledger, policy)
    severity_filter, type_filter, download = st.columns([1, 1.4, 1], vertical_alignment="bottom")
    severity = severity_filter.selectbox(
        "긴급도", [ALL, *reversed(policy["severity_levels"])], key="severity",
        format_func=lambda value: value if value == ALL else severity_label(value)[0],
    )
    # 정책에서 빠진 유형으로 접수된 과거 건도 고를 수 있게 한다.
    types = dict.fromkeys([*tools.incident_type_names(policy), *ledger["incident_type"]])
    kind = type_filter.selectbox("사고 유형", [ALL, *types], key="type")
    rows = ledger
    if severity != ALL:
        rows = rows[rows["severity"] == severity]
    if kind != ALL:
        rows = rows[rows["incident_type"] == kind]
    download.download_button(
        "조회 결과 CSV 다운로드", tools.to_csv_bytes(rows), file_name="incidents.csv", mime="text/csv",
        key="download", on_click="ignore", disabled=rows.empty, width="stretch",
    )

    st.html(f'<div class="panel-title">접수된 사고 (전체 {len(ledger)}건 중 {len(rows)}건)</div>')
    if rows.empty:
        st.info("접수된 사고가 없습니다." if ledger.empty else "조건에 맞는 사고가 없습니다.")
        return

    # 목록이 바뀌면 선택을 초기화해 다른 사고의 상세 내용이 표시되지 않게 한다.
    listing = hashlib.sha256("|".join(rows["incident_id"]).encode()).hexdigest()[:12]
    table = rows[list(TABLE_COLUMNS)].rename(columns=TABLE_COLUMNS)
    table = table.style.map(lambda value: f"color: {severity_label(value)[1]}; font-weight: 700", subset=["긴급도"])
    table = table.map(lambda value: f"color: {RESOLUTION_COLORS[value]}; font-weight: 700", subset=["처리 상태"])
    event = st.dataframe(
        table, key=f"table_{listing}", hide_index=True, on_select="rerun", selection_mode="single-row",
        alt="접수된 사고 목록. 긴급도가 높은 순서",
    )
    selected = event.selection.rows
    st.html('<div class="panel-title">상세 내용</div>')
    if selected and selected[0] < len(rows):
        item = rows.iloc[selected[0]].to_dict()
        render_resolution(item)
        render_detail(item)
    else:
        st.caption("목록 왼쪽의 선택 칸을 누르면 접수서 전체 내용을 보고 처리 상태를 바꿀 수 있습니다.")
    st.html(f'<div class="notice">{escape(policy["notice"])}</div>')


def main() -> None:
    st.set_page_config(page_title="IncidentMate 보안 담당자", page_icon=PAGE_ICON, layout="wide")
    st.html(CSS)
    signed_in = st.session_state.get("officer") is True
    render_header(signed_in)
    if signed_in:
        render_ledger()
    else:
        render_login()


main()
