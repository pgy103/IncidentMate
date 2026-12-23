import pytest

import tools


@pytest.fixture
def csv_path(tmp_path, monkeypatch):
    """실제 접수대장을 건드리지 않도록 임시 CSV를 쓴다."""
    path = tmp_path / "data" / "incidents.csv"
    monkeypatch.setattr(tools.register_incident, "__defaults__", (path, None, None))
    monkeypatch.setattr(tools.find_incidents, "__defaults__", (path,))
    monkeypatch.setattr(tools.read_resolutions, "__defaults__", (path.with_name("incident_status.csv"),))
    monkeypatch.setattr(tools.save_resolution, "__defaults__", (path.with_name("incident_status.csv"), path, None))
    return path
