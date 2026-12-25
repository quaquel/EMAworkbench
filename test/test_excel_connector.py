"""Tests for the Excel connector, with a stand-in for Excel and pywin32."""

from types import SimpleNamespace

import pytest

from ema_workbench import RealParameter, ScalarOutcome, perform_experiments
from ema_workbench.connectors import excel


class Application:
    """An Excel with a single sheet, in which cell y contains 2 * x."""

    def __init__(self):
        self.cells = {}
        self.running = True
        self.Workbooks = SimpleNamespace(Count=0, Open=self.open)

    def open(self, path):
        self.Workbooks.Count += 1
        return SimpleNamespace(
            Close=lambda save: None,
            Sheets=lambda name: SimpleNamespace(
                Range=lambda cell: self.cells.setdefault(cell, SimpleNamespace())
            ),
        )

    def Calculate(self):
        self.cells["y"] = SimpleNamespace(Value=2 * self.cells["x"].Value)

    def Quit(self):
        self.running = False


@pytest.fixture
def model(tmp_path):
    (tmp_path / "model.xlsx").touch()
    model = excel.ExcelModel(
        "excel", wd=str(tmp_path), model_file="model.xlsx", default_sheet="Sheet1"
    )
    model.uncertainties = [RealParameter("x", 0, 1)]
    model.outcomes = [ScalarOutcome("y")]
    return model


def test_excel_of_the_user_and_second_call(model, monkeypatch):
    """Regression test: use a separate Excel, and start it again if needed.

    Previously, the connector used and then closed an Excel that was already
    running, with all its workbooks. A second call with the same model failed
    with "wb not open".
    """
    excel_of_the_user = Application()
    started = []

    def start(name):
        started.append(Application())
        return started[-1]

    client = SimpleNamespace(Dispatch=lambda name: excel_of_the_user, DispatchEx=start)
    monkeypatch.setattr(excel, "win32com", SimpleNamespace(client=client))

    for _ in range(2):
        experiments, outcomes = perform_experiments(model, 3)
        assert outcomes["y"] == pytest.approx(2 * experiments["x"])

    assert excel_of_the_user.running
    assert not excel_of_the_user.cells
    assert [application.running for application in started] == [False, False]
