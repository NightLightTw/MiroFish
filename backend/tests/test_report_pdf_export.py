import fitz
import pytest

from app import create_app
from app.services.report_agent import Report, ReportManager, ReportStatus
from app.utils.report_pdf import markdown_to_pdf_bytes

MARKDOWN = "# 種子庫報告\n\n**權力**與資源重組。\n\n| 欄位 | 數值 |\n|---|---|\n| 信任 | 高 |\n"


def pdf_text(data):
    return "".join(page.get_text() for page in fitz.open("pdf", data))


def test_traditional_chinese_text_survives_rendering():
    text = pdf_text(markdown_to_pdf_bytes(MARKDOWN))
    for phrase in ["種子庫報告", "權力", "資源重組", "信任"]:
        assert phrase in text


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(ReportManager, "REPORTS_DIR", str(tmp_path))
    ReportManager.save_report(Report(
        "report_fixture", "sim_fixture", "graph_fixture", "Scenario",
        ReportStatus.COMPLETED, markdown_content=MARKDOWN,
    ))
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_download_as_pdf(client):
    response = client.get("/api/report/report_fixture/download?format=pdf")
    assert response.status_code == 200
    assert response.mimetype == "application/pdf"
    assert "report_fixture.pdf" in response.headers["Content-Disposition"]
    assert "種子庫報告" in pdf_text(response.data)


def test_download_defaults_to_markdown(client):
    response = client.get("/api/report/report_fixture/download")
    assert response.status_code == 200
    assert response.data.decode("utf-8").replace("\r\n", "\n") == MARKDOWN


def test_download_rejects_unknown_format(client):
    assert client.get("/api/report/report_fixture/download?format=docx").status_code == 400


OVERSIZED_CELL = "long text " * 3000
OVERSIZED_TABLE = "# 標題\n\n| 欄位 | 數值 |\n|---|---|\n| %s | 高 |\n\n結尾段落\n" % OVERSIZED_CELL


def test_table_row_taller_than_a_page_still_renders_every_word():
    text = pdf_text(markdown_to_pdf_bytes(OVERSIZED_TABLE))
    assert text.count("long") == 3000
    assert "結尾段落" in text


def test_tables_that_fit_stay_tables_next_to_an_oversized_one():
    data = markdown_to_pdf_bytes(MARKDOWN + "\n" + OVERSIZED_TABLE)
    assert any(page.find_tables().tables for page in fitz.open("pdf", data))


def test_document_over_the_page_cap_is_a_controlled_error(client, monkeypatch):
    monkeypatch.setattr("app.utils.report_pdf.MAX_PAGES", 2)
    md_path = ReportManager._get_report_markdown_path("report_fixture")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("段落文字\n\n" * 400)
    response = client.get("/api/report/report_fixture/download?format=pdf")
    assert response.status_code == 422
    assert response.get_json()["success"] is False
