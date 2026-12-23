"""IncidentMate Streamlit 화면. 세션 상태와 사용자 승인을 관리한다."""

import secrets
from datetime import datetime
from html import escape

import streamlit as st

import tools
from agent import FIELD_QUESTIONS, AgentError, IncidentAgent
from ollama_client import LLMError, OllamaClient, Status
from tools import KST, REPORT_FIELDS, UNKNOWN, ApprovalGate, ToolError
from ui import CSS, PAGE_ICON, RESOLUTION_COLORS, badge, row, severity_label

GREETING = (
    "안녕하세요. IncidentMate입니다.\n\n"
    "발생한 보안 사고를 편하게 설명해 주세요. "
    "필요한 정보를 확인한 후 사고 접수를 도와드리겠습니다.\n\n"
    "비밀번호나 인증번호 원문은 입력하지 마세요."
)
EVENT_COLORS = {"완료": "#35D6B5", "진행": "#6FB1FF", "대기": "#FFD84D", "재시도": "#6FB1FF", "차단": "#FF9F43", "실패": "#FF5C5C"}
PANEL_HEIGHT = 520


# ---------------------------------------------------------------- 세션 상태


def reset_incident(notice: str = "") -> None:
    """새 접수를 시작한다. 이전 승인과 대화는 모두 버린다."""
    state = st.session_state
    state.gate = ApprovalGate()
    state.draft_id = f"DRF-{datetime.now(KST):%Y%m%d}-{secrets.token_hex(3).upper()}"
    state.agent = None
    state.chat = [{"role": "assistant", "content": GREETING}]
    state.report = None
    state.additional_checks = []
    state.draft_ready = False
    state.editing = False
    state.edited = False  # AI에게 아직 전달하지 않은 직접 수정이 있는지
    state.pending_text = None  # 분석할 사용자 메시지
    state.pending_register = False
    state.error = None
    state.result = None
    state.notice = notice


@st.cache_resource
def get_client() -> OllamaClient:
    """모든 세션이 함께 쓰는 연결. 대화 내용은 담지 않는다."""
    return OllamaClient()


def check_status() -> None:
    """Ollama 서버와 모델의 실제 상태를 조회하고, 준비가 필요하면 모델을 미리 올린다."""
    state = st.session_state
    try:
        client = get_client()
    except LLMError as error:
        state.client, state.status = None, Status("error", str(error))
        return
    state.client, state.status = client, client.status()
    if state.status.state == "loading":
        client.preload()


def is_busy() -> bool:
    state = st.session_state
    return state.error is None and (state.pending_text is not None or state.pending_register)


# ---------------------------------------------------------------- 버튼 동작


def on_message() -> None:
    state = st.session_state
    text = (state.chat_text or "").strip()
    if text and not is_busy():
        text = tools.mask_sensitive(text)
        state.chat.append({"role": "user", "content": text})
        # 앞선 메시지의 분석이 실패했다면 그 내용도 함께 분석한다.
        state.pending_text = f"{state.pending_text}\n{text}" if state.pending_text else text
        state.pending_register = False
        state.error = None
        state.gate.new_version()
        state.draft_ready = False
        state.editing = False
        state.notice = ""


def on_retry() -> None:
    st.session_state.error = None


def on_edit() -> None:
    st.session_state.editing = True


def on_approve(version: int) -> None:
    """승인은 이 버튼에서만 발생한다. 화면에 표시된 접수서의 버전과 내용에 승인을 묶는다."""
    state = st.session_state
    if state.draft_ready and not state.pending_register and state.result is None:
        state.gate.approve(state.report, version)
        if not state.gate.is_approved:
            return
        state.agent.log("완료", "사용자 승인", f"접수 승인 버튼 클릭, 초안 버전 {version}")
        state.pending_register = True
        state.error = None


def on_cancel() -> None:
    reset_incident("접수를 취소했습니다. 접수대장에는 저장되지 않았습니다.")


# ---------------------------------------------------------------- 화면


def render_header() -> None:
    state = st.session_state
    left, info, button = st.columns([5, 4, 1.4], vertical_alignment="center")
    left.html('<div class="logo">Incident<span>Mate</span></div><div class="tagline">Local AI Security Incident Reporting Agent</div>')
    color, label = {
        "ready": ("#3DDC84", "로컬 AI 사용 가능"),
        "loading": ("#FFD84D", "모델 준비 중"),
        "missing": ("#FF5C5C", "모델 미설치"),
        "error": ("#FF5C5C", "Ollama 연결 실패"),
    }[state.status.state]
    if state.client is not None:
        label += f" · {state.client.model}"
    now = datetime.now(KST)
    weekday = "월화수목금토일"[now.weekday()]
    with info:
        # 서버를 다시 실행하지 않고 브라우저에서 시각만 갱신한다.
        st.html(
            f"""<div class="head-info"><span class="dot" style="background:{color}"></span>{escape(label)}<br>
            <span id="im-clock">{now:%Y-%m-%d} ({weekday}) {now:%H:%M}</span> KST</div>
            <script>
            clearInterval(window.imClock);
            window.imClock = setInterval(() => {{
              const el = document.getElementById("im-clock");
              if (!el) return;
              const p = Object.fromEntries(new Intl.DateTimeFormat("ko-KR", {{timeZone: "Asia/Seoul", year: "numeric",
                month: "2-digit", day: "2-digit", weekday: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23"}})
                .formatToParts(new Date()).map(x => [x.type, x.value]));
              el.textContent = `${{p.year}}-${{p.month}}-${{p.day}} (${{p.weekday}}) ${{p.hour}}:${{p.minute}}`;
            }}, 5000);
            </script>""",
            unsafe_allow_javascript=True,
        )
    button.button("신규 접수", key="new_incident", on_click=reset_incident, disabled=is_busy(), width="stretch")


@st.fragment(run_every="3s")
def watch_loading() -> None:
    """모델이 준비되면 화면의 연결 상태를 갱신한다."""
    if get_client().status().state != "loading":
        st.rerun()
    st.caption("로컬 AI 모델을 준비하고 있습니다. 지금 신고를 입력해도 준비가 끝나는 대로 분석합니다.")


def render_connection_help() -> None:
    state = st.session_state
    if state.error or is_busy():
        return  # 작업 중 오류는 채팅 패널에서 재시도 버튼과 함께 안내한다.
    if state.status.state == "loading":
        watch_loading()
    elif state.status.state != "ready":
        st.error(state.status.message)
        st.button("다시 확인", key="recheck")  # 화면을 다시 실행하면 상태를 새로 조회한다.


def render_chat():
    """채팅 패널을 그리고, 진행 상태를 표시할 자리를 반환한다."""
    state = st.session_state
    st.html('<div class="panel-title">AI 사고 신고 채팅</div>')
    with st.container(height=PANEL_HEIGHT, border=True, key="chat_panel"):
        if state.notice:
            st.info(state.notice)
        for message in state.chat:
            with st.chat_message(message["role"], avatar=":material/shield:" if message["role"] == "assistant" else ":material/person:"):
                # 입력과 AI 응답을 마크다운이나 HTML로 해석하지 않는다.
                st.html(f'<div class="msg">{escape(message["content"])}</div>')
        progress = st.empty()  # 오류 안내와 진행 상태가 같은 자리를 쓴다.
        if state.error:
            with progress.container():
                st.error(state.error)
                if state.pending_text:
                    st.caption("같은 내용으로 다시 시도하거나, 아래 입력창에 내용을 새로 입력할 수 있습니다.")
                st.button("다시 시도", key="retry", type="primary", on_click=on_retry)
    st.chat_input(
        "사고 상황을 입력하세요.",
        key="chat_text",
        max_chars=2000,
        on_submit=on_message,
        disabled=state.status.state in ("missing", "error") or is_busy(),
    )
    return progress


def report_status() -> tuple[str, str]:
    state = st.session_state
    if state.pending_register:
        return ("등록 재시도 필요", "#FF9F43") if state.error else ("등록 중", "#6FB1FF")
    if state.draft_ready:
        return "승인 대기", "#FFD84D"
    if state.report or state.pending_text:
        return "정보 수집 중", "#6FB1FF"
    return "신고 대기", "#93A4BD"


def render_report() -> None:
    state = st.session_state
    report = state.report or {field: UNKNOWN for field in REPORT_FIELDS}
    status, status_color = report_status()
    severity, severity_color = severity_label(report["severity"])
    html = f'<div class="badges">{badge(status, status_color)}{badge("긴급도 " + severity, severity_color)}</div>'
    if state.report:
        html += row("접수 초안 ID", f"{state.draft_id} (버전 {state.gate.version})")
    html += "".join(row(label, report[field]) for field, label in REPORT_FIELDS.items() if field != "severity")
    checks = "".join(f"<li>{escape(item)}</li>" for item in state.additional_checks)
    html += (
        '<div class="row"><div class="k">추가 확인 필요 항목</div>'
        f'<div class="v{"" if checks else " unknown"}">{f"<ul>{checks}</ul>" if checks else "없음" if state.report else UNKNOWN}</div></div>'
    )
    html += f'<div class="notice">{escape(state.policy["notice"])}</div>'
    st.html(html)


def render_edit_form() -> None:
    state = st.session_state
    report = state.report
    type_options = [*tools.incident_type_names(state.policy), UNKNOWN]
    severity_options = [*reversed(state.policy["severity_levels"]), UNKNOWN]
    with st.form("edit_form", border=False):
        values = {
            "incident_type": st.selectbox("사고 유형", type_options, index=type_options.index(report["incident_type"])),
            "severity": st.selectbox(
                "긴급도", severity_options, index=severity_options.index(report["severity"]),
                format_func=lambda value: severity_label(value)[0],
            ),
        }
        for field, label in REPORT_FIELDS.items():
            if field in values:
                continue
            if field in ("occurred_at", "affected_device"):
                values[field] = st.text_input(label, report[field], max_chars=200)
            else:
                values[field] = st.text_area(label, report[field], max_chars=tools.MAX_FIELD_LENGTH, height=90)
        save, discard = st.columns(2)
        saved = save.form_submit_button("수정 저장", type="primary", width="stretch")
        discarded = discard.form_submit_button("수정 취소", width="stretch")
    if saved:
        updated = tools.normalize_report(values)
        validation = tools.validate_incident(updated, None, state.policy)
        if not validation["valid"]:
            st.error(" ".join(validation["errors"]))
            return
        if updated != report:
            state.report = updated
            state.edited = True
            state.gate.new_version()
            state.pending_register = False
            state.error = None
            state.agent.log("완료", "접수서 수정", f"사용자가 직접 수정, 초안 버전 {state.gate.version}")
            state.agent.log("완료", "validate_incident 실행", "수정 후 재검증, 통과")
            state.agent.log("대기", "사용자 승인")
    if saved or discarded:
        state.editing = False
        st.rerun()


def render_report_panel() -> None:
    state = st.session_state
    st.html('<div class="panel-title">사고 접수서</div>')
    with st.container(height=PANEL_HEIGHT, border=True, key="report_panel"):
        if state.editing:
            render_edit_form()
        else:
            render_report()

    problems = tools.report_problems(state.report, state.policy) if state.draft_ready else []
    locked = is_busy() or state.editing
    edit, approve, cancel = st.container(key="report_actions").columns(3, gap="small")
    edit.button("접수 내용 수정", key="edit", on_click=on_edit, disabled=locked or not state.draft_ready, width="stretch")
    approve.button(
        "접수 승인", key="approve", type="primary", on_click=on_approve, args=(state.gate.version,), width="stretch",
        disabled=locked or not state.draft_ready or bool(problems) or state.pending_register,
    )
    cancel.button("접수 취소", key="cancel", on_click=on_cancel, disabled=is_busy() or len(state.chat) == 1, width="stretch")
    blank = [REPORT_FIELDS[name] for name in FIELD_QUESTIONS if state.report and state.report[name] == UNKNOWN]
    if state.draft_ready and blank and not locked:
        st.info(f"아직 확인되지 않은 항목이 있습니다: {', '.join(blank)}. 아는 내용이 있으면 채팅으로 알려 주시거나 접수 내용을 수정해 주세요.")
    if problems and not state.editing:
        st.warning("승인하려면 접수 내용을 수정해 주세요. " + " ".join(problems))


def render_done() -> None:
    state = st.session_state
    result = state.result
    with st.container(border=True, key="done_panel"):
        severity, color = severity_label(result["severity"])
        st.html(
            '<div class="done-title">사고 접수가 완료되었습니다</div>'
            f'<div class="done-id">{escape(result["incident_id"])}</div>'
            f'<div class="badges">{badge(result["status"], "#35D6B5")}{badge("긴급도 " + severity, color)}</div>'
            + row("접수 일시", result["created_at"] + " (KST)")
            + row("사고 유형", result["incident_type"])
            + row("저장 검증", "CSV에서 다시 읽어 승인된 내용과 일치함을 확인했습니다.")
            + f'<div class="notice">{escape(state.policy["notice"])}</div>'
        )
        download, new, _ = st.columns([1.4, 1.2, 3])
        try:
            download.download_button(
                "내 접수 내역 CSV 다운로드", tools.to_csv_bytes(tools.find_incidents([result["incident_id"]])),
                file_name=f"{result['incident_id']}.csv", mime="text/csv", on_click="ignore", width="stretch",
            )
        except (ToolError, OSError):
            download.error("CSV 파일을 읽을 수 없습니다.")
        new.button("신규 사고 접수", key="new_after_done", type="primary", on_click=reset_incident, width="stretch")
    with st.expander("저장된 접수서 내용"):
        st.html("".join(row(label, state.report[field]) for field, label in REPORT_FIELDS.items()))


def render_history() -> None:
    """이 세션에서 접수한 사고만 접수대장에서 읽어 보여준다. 다른 사용자의 접수 건은 조회하지 않는다."""
    state = st.session_state
    title, refresh = st.columns([6, 1.2], vertical_alignment="center")
    title.html(f'<div class="panel-title">내 접수 내역 ({len(state.my_incidents)}건)</div>')
    if not state.my_incidents:
        st.caption("아직 접수한 사고가 없습니다. 접수를 완료하면 여기에서 다시 볼 수 있습니다.")
        return
    try:
        rows = tools.find_incidents(state.my_incidents)
    except (ToolError, OSError, ValueError):
        st.error("접수대장을 읽을 수 없습니다. CSV 파일이 다른 프로그램에서 열려 있는지 확인해 주세요.")
        return
    # 누르면 화면을 다시 실행해 처리 상태를 새로 읽는다. 분석 중에는 작업이 끊기지 않도록 막는다.
    refresh.button("처리 상태 새로고침", key="refresh_history", disabled=is_busy(), width="stretch")
    try:
        rows = tools.with_resolutions(rows, tools.read_resolutions())
    except (ToolError, OSError, ValueError):
        st.warning("처리 상태를 읽을 수 없어 접수 내용만 표시합니다.")
    for item in reversed(rows.to_dict("records")):
        resolution = item.get("resolution", UNKNOWN)
        changed = item.get("resolution_updated_at", "")
        severity, _ = severity_label(item["severity"])
        label = f"{item['incident_id']} · {resolution} · {item['incident_type']} · {severity} · {item['created_at'][:16]}"
        with st.expander(label, key=f"history_{item['incident_id']}"):
            st.html(
                f'<div class="badges">{badge(resolution, RESOLUTION_COLORS.get(resolution, "#93A4BD"))}{badge("긴급도 " + severity, severity_label(item["severity"])[1])}</div>'
                + row("접수 일시", item["created_at"] + " (KST)")
                + (row("상태 변경 일시", changed + " (KST)") if changed else "")
                + "".join(row(label, item[field]) for field, label in REPORT_FIELDS.items() if field != "severity")
            )
    if len(rows) > 1:
        st.download_button(
            "내 접수 내역 전체 CSV 다운로드", tools.to_csv_bytes(rows), key="download_history",
            file_name="my_incidents.csv", mime="text/csv", on_click="ignore",
        )


def render_events() -> None:
    state = st.session_state
    events = state.agent.events if state.agent else []
    with st.expander(f"AI Agent 실행 기록 ({len(events)}건)", expanded=state.result is not None):
        if not events:
            st.caption("아직 실행된 작업이 없습니다.")
            return
        st.html(
            "".join(
                f'<div class="event"><span class="t">{event["time"]}</span>'
                f'<b style="color:{EVENT_COLORS[event["status"]]}">[{event["status"]}]</b> {escape(event["name"])}'
                f'<span class="d">{escape(event["detail"])}</span>'
                + (f'<span class="s">{event["seconds"]:.1f}초</span>' if event["seconds"] is not None else "")
                + "</div>"
                for event in events
            )
        )


# ---------------------------------------------------------------- Agent 실행


def run_pending(progress) -> None:
    """대기 중인 작업을 실행한다. 이 시점에는 모든 버튼이 비활성화되어 있다."""
    state = st.session_state
    registering = state.pending_register
    if state.agent is None:
        state.agent = IncidentAgent(state.client, state.gate, state.policy)
    agent = state.agent
    with progress.container():
        status = st.status("승인된 접수서를 등록하고 있습니다." if registering else "로컬 AI가 신고 내용을 분석하고 있습니다.")
    agent.on_event = lambda name: status.update(label=f"로컬 AI 분석 중: {name}")
    try:
        if registering:
            state.result = agent.register(state.report)
            state.pending_register = False
            if state.result["incident_id"] not in state.my_incidents:
                state.my_incidents.append(state.result["incident_id"])
        else:
            outcome = agent.analyze(state.pending_text, state.report if state.edited else None)
            state.report = outcome["report"]
            state.additional_checks = outcome["additional_checks"]
            state.draft_ready = outcome["status"] == "draft_ready"
            state.gate.new_version()
            questions = "\n".join(f"{i}. {q}" for i, q in enumerate(outcome["questions"], 1))
            state.chat.append({"role": "assistant", "content": f"{outcome['message']}\n\n{questions}".strip()})
            state.pending_text = None
            state.edited = False
    except (AgentError, ToolError) as error:
        state.error = str(error)
    finally:
        agent.on_event = None
    st.rerun()


def main() -> None:
    st.set_page_config(page_title="IncidentMate", page_icon=PAGE_ICON, layout="wide")
    st.html(CSS)
    state = st.session_state
    if "gate" not in state:
        try:
            state.policy = tools.load_policy()
        except ToolError as error:
            st.error(error.message)
            st.stop()
        state.my_incidents = []  # 이 세션에서 접수한 번호. 신규 접수를 시작해도 유지한다.
        reset_incident()

    check_status()
    render_header()
    render_connection_help()
    if state.result is not None:
        render_done()
        render_events()
        render_history()
        return

    left, right = st.columns([55, 45], gap="medium")
    with left:
        progress = render_chat()
    with right:
        render_report_panel()
    render_events()
    render_history()
    if is_busy():
        run_pending(progress)


main()
