import pytest

from src.ui import report_exporter


def test_reports_work_offline_and_preserve_text(tmp_path, monkeypatch):
    from pathlib import Path

    db = report_exporter.db
    monkeypatch.setattr(db, "get_paper_account", lambda: {})
    monkeypatch.setattr(db, "get_active_strategies", lambda: [{"name": "A & B <test>"}])
    monkeypatch.setattr(db, "get_active_traders", lambda: [])
    monkeypatch.setattr(db, "get_paper_trade_history", lambda **_: [])
    html = Path(report_exporter.export_html_report(str(tmp_path))).read_text(encoding="utf-8")
    assert "Paper Performance Report" in html
    assert "A &amp; B &lt;test&gt;" in html
    assert "<script" not in html
    assert "Content-Security-Policy" in html


def test_vault_credentials_require_https_and_do_not_follow_redirects(monkeypatch):
    from types import SimpleNamespace
    from src.core import secret_manager

    monkeypatch.setenv("VAULT_ADDR", "http://vault.test")
    monkeypatch.setenv("VAULT_TOKEN", "synthetic-vault-token")
    monkeypatch.setenv("VAULT_SECRET_PATH", "kv/data/trader")
    calls = []

    def response(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(status_code=302)

    monkeypatch.setattr(secret_manager.requests, "get", response)
    with pytest.raises(secret_manager.SecretManagerError, match="HTTPS origin"):
        secret_manager.load_agent_private_key("vault")
    assert calls == []

    monkeypatch.setenv("VAULT_ADDR", "https://vault.test")
    with pytest.raises(secret_manager.SecretManagerError, match="HTTP 302"):
        secret_manager.load_agent_private_key("vault")
    assert len(calls) == 1 and calls[0]["allow_redirects"] is False


def test_csv_export_sanitizes_formula_cells():
    assert report_exporter._csv_safe_cell("=HYPERLINK('https://evil')") == "'=HYPERLINK('https://evil')"
    assert report_exporter._csv_safe_cell("+SUM(1,1)") == "'+SUM(1,1)"
    assert report_exporter._csv_safe_cell(" BTC") == "' BTC"
    assert report_exporter._csv_safe_cell("BTC") == "BTC"


def test_keys_are_blanked_out_in_the_log_file_too(tmp_path, monkeypatch):
    import logging
    from src.core import boot

    monkeypatch.setattr(boot.config, "LOG_DIR", str(tmp_path))
    root = logging.getLogger()
    before, level = list(root.handlers), root.level
    try:
        boot.setup_logging().info("signed with 0x%s", "ab" * 32)
        text = (tmp_path / "bot.log").read_text(encoding="utf-8")
        assert "signed with [REDACTED]" in text and "abab" not in text
    finally:
        for handler in [h for h in root.handlers if h not in before]:
            root.removeHandler(handler)
            handler.close()
        root.setLevel(level)
