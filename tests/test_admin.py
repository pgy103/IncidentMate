"""보안 담당자 화면 테스트. 임시 접수대장과 테스트용 비밀번호를 쓴다."""

from types import SimpleNamespace

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import tools
from test_tools import NOW, make_report, register

ADMIN = str(tools.BASE_DIR / "admin.py")
PASSWORD = "test-password-1"


@pytest.fixture
def ledger(csv_path, monkeypatch):
    monkeypatch.setattr(tools.read_ledger, "__defaults__", (csv_path,))
    register(make_report(affected_device="기기 A"), csv_path, NOW)
    register(make_report(incident_type="저장매체 및 업무기기 분실", severity="MEDIUM", affected_device="기기 B"), csv_path, NOW.replace(hour=11))
    return csv_path


@pytest.fixture
def start(ledger):
    st.cache_resource.clear()

    def open_page(password=PASSWORD):
        app = AppTest.from_file(ADMIN, default_timeout=20)
        # 실제 .streamlit/secrets.toml을 읽지 않도록 항상 테스트용 값을 넣는다.
        app.secrets = {"UNRELATED": "x"} if password is None else {"ADMIN_PASSWORD": password}
        app.run()
        assert not app.exception
        return app

    yield open_page
    st.cache_resource.clear()


def login(app, password=PASSWORD):
    app.text_input[0].set_value(password)
    app.button[0].click().run()
    assert not app.exception
    return app


def html(app):
    return " ".join(item.proto.body for item in app.get("html"))


def test_nothing_is_read_before_login(start, monkeypatch):
    def forbidden(*_):
        raise AssertionError("로그인 전에 접수대장을 읽었습니다.")

    monkeypatch.setattr(tools, "read_ledger", forbidden)
    app = start()
    assert not app.dataframe and "접수된 사고" not in html(app)
    login(app, "wrong-password")
    assert "올바르지 않습니다" in app.error[0].value and not app.dataframe


@pytest.mark.parametrize("password", [None, "", "short"])
def test_page_stays_closed_without_proper_password(start, password):
    app = start(password)
    assert "설정되지 않아" in app.error[0].value
    assert not app.text_input and not app.dataframe


def test_repeated_failures_lock_every_session(start):
    app = start()
    for _ in range(5):
        login(app, "wrong-password")
    assert "잠깁니다" in app.error[0].value
    other = login(start())  # 새 창에서 올바른 비밀번호를 넣어도 잠금이 유지된다
    assert "잠겼습니다" in other.error[0].value and not other.dataframe


def test_lists_all_incidents_by_severity_and_filters(start):
    app = login(start())
    assert list(app.dataframe[0].value["피해 기기"]) == ["기기 A", "기기 B"]
    app.selectbox(key="severity").set_value("HIGH").run()
    assert list(app.dataframe[0].value["피해 기기"]) == ["기기 A"] and "2건 중 1건" in html(app)
    app.selectbox(key="type").set_value("저장매체 및 업무기기 분실").run()
    assert not app.dataframe and "조건에 맞는" in app.info[0].value


def test_refresh_shows_new_incident_and_viewing_changes_nothing(start, ledger):
    app = login(start())
    register(make_report(affected_device="기기 C"), ledger, NOW.replace(hour=12))
    before = ledger.read_bytes()
    app.button(key="refresh").click().run()
    assert len(app.dataframe[0].value) == 3
    assert ledger.read_bytes() == before


def test_same_second_incidents_are_ordered_by_number(start, ledger):
    for name in ("기기 C", "기기 D"):
        register(make_report(affected_device=name), ledger, NOW.replace(hour=12))
    assert list(login(start()).dataframe[0].value["피해 기기"])[:2] == ["기기 D", "기기 C"]


def test_severity_order_puts_unknown_last_and_newest_first_within_level():
    rows = [("1", "LOW"), ("2", "CRITICAL"), ("3", "미확인"), ("4", "HIGH"), ("5", "CRITICAL"), ("6", "MEDIUM")]
    ledger = pd.DataFrame([{"incident_id": i, "created_at": f"2026-01-01 00:00:0{i}", "severity": level} for i, level in rows])
    assert list(tools.sort_by_severity(ledger, tools.load_policy())["incident_id"]) == ["5", "2", "4", "6", "1", "3"]


def select_row(monkeypatch, index):
    """AppTest는 표의 행 선택을 지원하지 않아 선택 결과만 대신 넣는다."""
    original = st.dataframe

    def fake(*args, **kwargs):
        original(*args, **kwargs)
        return SimpleNamespace(selection=SimpleNamespace(rows=[index]))

    monkeypatch.setattr(st, "dataframe", fake)


def test_resolution_is_saved_without_touching_the_ledger(start, ledger, monkeypatch):
    before = ledger.read_bytes()
    select_row(monkeypatch, 0)
    app = login(start())
    assert list(app.dataframe[0].value["처리 상태"]) == ["미해결", "미해결"]
    assert app.button(key="save_resolution").disabled  # 바꾼 것이 없으면 저장할 수 없다
    app.segmented_control[0].set_value("해결").run()
    assert tools.read_resolutions().empty  # 저장 버튼을 누르기 전에는 기록하지 않는다
    app.button(key="save_resolution").click().run()
    assert not app.exception and "저장했습니다" in app.success[0].value
    assert list(app.dataframe[0].value["처리 상태"]) == ["해결", "미해결"]
    assert list(login(start()).dataframe[0].value["처리 상태"]) == ["해결", "미해결"]  # 다시 접속해도 유지
    app.segmented_control[0].set_value("미해결").run()
    app.button(key="save_resolution").click().run()
    assert list(tools.read_resolutions()["resolution"]) == ["미해결"]
    assert ledger.read_bytes() == before


def test_invalid_resolution_requests_are_rejected(ledger):
    incident_id = tools.read_ledger()["incident_id"][0]
    for args in ((incident_id, "삭제"), ("INC-20000101-999", "해결")):
        with pytest.raises(tools.ToolError):
            tools.save_resolution(*args)
    assert tools.read_resolutions().empty


def test_broken_status_file_is_reported_and_kept(start, ledger):
    path = ledger.with_name("incident_status.csv")
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    app = login(start())
    assert "처리 상태 파일" in app.error[0].value and not app.dataframe
    with pytest.raises(tools.ToolError):
        tools.save_resolution(tools.read_ledger()["incident_id"][0], "해결")
    assert path.read_text(encoding="utf-8") == "a,b\n1,2\n"


def test_logout_closes_the_ledger(start):
    app = login(start())
    app.button(key="logout").click().run()
    assert not app.dataframe and app.text_input


def test_reporter_page_does_not_mention_officer_page():
    text = (tools.BASE_DIR / "app.py").read_text(encoding="utf-8")
    assert "8502" not in text and "admin" not in text.lower() and "read_ledger" not in text
