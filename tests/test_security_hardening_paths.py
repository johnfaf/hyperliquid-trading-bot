import pytest

from src.analysis.spreadsheet import csv_safe_cell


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
    assert csv_safe_cell("=HYPERLINK('https://evil')") == "'=HYPERLINK('https://evil')"
    assert csv_safe_cell("+SUM(1,1)") == "'+SUM(1,1)"
    assert csv_safe_cell(" BTC") == "' BTC"
    assert csv_safe_cell("BTC") == "BTC"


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
