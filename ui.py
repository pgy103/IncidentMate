"""신고자 화면과 보안 담당자 화면이 함께 쓰는 디자인 요소."""

from html import escape

import tools
from tools import UNKNOWN

SEVERITY = {
    "CRITICAL": ("심각", "#FF5C5C"),
    "HIGH": ("높음", "#FF9F43"),
    "MEDIUM": ("보통", "#FFD84D"),
    "LOW": ("낮음", "#3DDC84"),
}
RESOLUTION_COLORS = {"미해결": "#FF9F43", "해결": "#35D6B5"}
# 아이콘 글꼴을 쓰면 브라우저가 외부 서버에 접속하므로 그림을 직접 넣는다.
PAGE_ICON = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="64" height="64">'
    '<path fill="#35D6B5" d="M12 1 3 5v6c0 5.5 3.8 10.7 9 12 5.2-1.3 9-6.5 9-12V5z"/></svg>'
)

CSS = """
<style>
.block-container {padding: 1.4rem 2.2rem 2rem; max-width: 1500px;}
/* Streamlit 기본 헤더의 경계가 로고와 날짜를 가로지르지 않도록 통째로 숨긴다. */
header[data-testid="stHeader"], [data-testid="stDecoration"], #MainMenu, footer, [data-testid="stStatusWidget"] {display: none;}
html, body, [class*="st-"] {word-break: keep-all; overflow-wrap: anywhere;}
.logo {font-size: 1.7rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.2; color: #E6EDF7;}
.logo span {color: #35D6B5;}
.tagline {color: #93A4BD; font-size: .85rem;}
.head-info {text-align: right; font-size: .85rem; color: #93A4BD; line-height: 1.6;}
.dot {display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px;}
.panel-title {font-size: 1rem; font-weight: 700; color: #E6EDF7; border-left: 3px solid #2F81F7; padding-left: 10px;}
.st-key-chat_panel, .st-key-report_panel, .st-key-done_panel {background: #0C1322; border-color: #1E2B42 !important;}
.badges {display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px;}
.badge {padding: 4px 12px; border-radius: 6px; font-size: .85rem; font-weight: 700; border: 1px solid;}
.row {display: grid; grid-template-columns: 120px 1fr; gap: 12px; padding: 8px 0; border-bottom: 1px solid #18243A; font-size: .9rem; line-height: 1.55;}
.row .k {color: #93A4BD;}
.row .v {color: #E6EDF7;}
.row .v.unknown {color: #8595AE;}
.row ul {margin: 0; padding-left: 1.1rem;}
.row li {font-size: .9rem; margin: 0;}
.msg {white-space: pre-wrap; line-height: 1.6; font-size: .95rem;}
.notice {color: #8595AE; font-size: .78rem; margin-top: 10px; line-height: 1.5;}
.event {font-size: .87rem; padding: 5px 0; border-bottom: 1px solid #18243A;}
.event .t {color: #8595AE; margin-right: 10px;}
.event .d {color: #93A4BD; margin-left: 8px;}
.event .s {color: #6FB1FF; margin-left: 8px;}
.st-key-approve button:not(:disabled) {background: #35D6B5; border-color: #35D6B5; color: #06231D; font-weight: 700;}
.st-key-approve button:not(:disabled):hover {background: #5FE3C8; border-color: #5FE3C8; color: #06231D;}
.st-key-approve button:not(:disabled) p {font-weight: 700;}
.st-key-report_actions button {padding-left: 6px; padding-right: 6px;}
.st-key-report_actions button p {white-space: nowrap; font-size: .92rem;}
.done-title {font-size: 1.4rem; font-weight: 800; color: #35D6B5;}
.done-id {font-size: 2rem; font-weight: 800; letter-spacing: .02em; color: #E6EDF7; margin: 4px 0 10px;}
</style>
"""


def severity_label(value: str) -> tuple[str, str]:
    name, color = SEVERITY.get(value, (UNKNOWN, "#93A4BD"))
    return (f"{value} - {name}" if value in SEVERITY else UNKNOWN), color


def badge(text: str, color: str) -> str:
    return f'<span class="badge" style="color:{color};border-color:{color}66;background:{color}1A">{escape(text)}</span>'


def row(label: str, value: str) -> str:
    css = "v unknown" if tools.is_unknown(value) else "v"
    return f'<div class="row"><div class="k">{escape(label)}</div><div class="{css}">{escape(value)}</div></div>'
