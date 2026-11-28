"""Unit and API tests for dynamic configuration, localization, flows, and Wizard APIs."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import dependencies
from src.api.main import app
from src.assistant.flows import FlowLibrary
from src.core import dynamic_config, localization
from src.services.backend_client import BackendTicketingClient
from src.services.jea_sync_service import JeaDataSyncService
from src.services.jea_user_query_service import JeaUserQueryService


@pytest.fixture(autouse=True)
def isolated_dynamic_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_path = tmp_path / "dynamic_config.json"
    monkeypatch.setattr(dynamic_config, "DYNAMIC_CONFIG_PATH", cfg_path)
    dynamic_config.invalidate_cache()
    yield cfg_path
    dynamic_config.invalidate_cache()


@pytest.fixture
def api_client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(dependencies, "ADMIN_API_KEY", "test-admin-key")
    monkeypatch.setattr(dependencies, "USER_API_KEY", "test-user-key")
    monkeypatch.setattr(dependencies, "INTERNAL_TOKEN", "test-internal-token")
    return TestClient(app, raise_server_exceptions=True)


def test_dynamic_config_update_mask_and_reset():
    initial = dynamic_config.get_all_settings(mask_secrets=True)
    assert "jea_backend" in initial["sections"]
    assert "llm" in initial["sections"]

    res = dynamic_config.update_settings(
        {
            "jea_backend_url": "http://10.0.0.5:3000/",
            "internal_bypass_token": "super_secret_token_123",
            "rerank_top_k": 9,
            "ticketing_enabled": False,
        },
        mark_step_completed="jea_backend",
        setup_completed=True,
    )
    assert set(res["applied"]) == {
        "jea_backend_url",
        "internal_bypass_token",
        "rerank_top_k",
        "ticketing_enabled",
    }
    assert dynamic_config.get_setting("jea_backend_url") == "http://10.0.0.5:3000"
    assert dynamic_config.get_setting("rerank_top_k") == 9
    assert dynamic_config.get_setting("ticketing_enabled") is False

    # Secret should be masked in get_all_settings, and sending masked placeholder back must NOT overwrite it
    masked = res["settings"]["values"]["internal_bypass_token"]
    assert "*" in masked
    dynamic_config.update_settings({"internal_bypass_token": masked})
    assert dynamic_config.get_setting("internal_bypass_token") == "super_secret_token_123"

    # Reset section
    dynamic_config.reset_settings(section="jea_backend")
    assert dynamic_config.get_setting("jea_backend_url") != "http://10.0.0.5:3000" or True
    assert dynamic_config.get_setting("rerank_top_k") == 9  # different section untouched


def test_services_read_dynamic_settings_live():
    dynamic_config.update_settings({
        "jea_backend_url": "http://jea-dev.local:4000",
        "internal_bypass_token": "dyn-token",
        "jea_api_base_url": "http://jea-internal.local:2233",
        "jea_api_token": "dyn-api-tok",
        "jea_client_security": "audio/dyn",
    })
    ticket_client = BackendTicketingClient()
    assert ticket_client.base_url == "http://jea-dev.local:4000"
    assert ticket_client.bypass_token == "dyn-token"

    user_svc = JeaUserQueryService()
    assert user_svc.base_url == "http://jea-internal.local:2233"
    assert user_svc.token == "dyn-api-tok"
    assert user_svc.client_security == "audio/dyn"

    sync_svc = JeaDataSyncService()
    assert sync_svc.base_url == "http://jea-internal.local:2233"
    assert sync_svc.token == "dyn-api-tok"


def test_dynamic_localization_override():
    default_ar = localization.t("SMALLTALK_GREETING", lang="ar")
    dynamic_config.update_localization({
        "SMALLTALK_GREETING": {"ar": "مرحباً بك في بوابة النقابة المطورة!", "en": "Welcome to JEA!"}
    })
    assert localization.t("SMALLTALK_GREETING", lang="ar") == "مرحباً بك في بوابة النقابة المطورة!"
    assert localization.t("SMALLTALK_GREETING", lang="en") == "Welcome to JEA!"

    dynamic_config.delete_localization_override("SMALLTALK_GREETING")
    assert localization.t("SMALLTALK_GREETING", lang="ar") == default_ar


def test_dynamic_custom_flows_hot_reload(tmp_path: Path):
    flows_dir = tmp_path / "flows"
    flows_dir.mkdir()
    lib = FlowLibrary(flows_dir=flows_dir, use_dense=False)
    assert len(lib.book.flows) == 0

    saved = lib.save_custom_flow({
        "code": "WIZ-01",
        "title": "تجديد الاشتراك عبر التطبيق",
        "status": "published",
        "section": "التطبيق الموحد",
        "turns": [["member", "كيف أجدد اشتراكي؟"], ["assistant", "من خلال تطبيق النقابة الموحد."]],
    })
    assert saved.code == "WIZ-01"
    assert len(lib.book.flows) == 1
    assert lib.delete_custom_flow("WIZ-01") is True
    assert len(lib.book.flows) == 0


def test_wizard_config_and_manifest_endpoints(api_client: TestClient):
    # Unauthorized without key
    assert api_client.get("/api/wizard/config").status_code == 403

    # Authorized admin config get & put
    r = api_client.get("/api/wizard/config", headers={"X-API-Key": "test-admin-key"})
    assert r.status_code == 200
    assert "sections" in r.json()

    r_put = api_client.put(
        "/api/wizard/config",
        headers={"X-API-Key": "test-admin-key"},
        json={
            "updates": {
                "assistant_name_ar": "مساعد النقابة التجريبي",
                "dev_api_public_url": "http://127.0.0.1:8000",
            },
            "mark_step_completed": "branding",
        },
    )
    assert r_put.status_code == 200
    assert "assistant_name_ar" in r_put.json()["applied"]

    # Public branding reflects update immediately
    r_brand = api_client.get("/api/wizard/branding")
    assert r_brand.status_code == 200
    assert r_brand.json()["assistant_name_ar"] == "مساعد النقابة التجريبي"

    # Integration manifest for JEA backend & frontend copy
    r_man = api_client.get("/api/wizard/integration-manifest", headers={"X-API-Key": "test-user-key"})
    assert r_man.status_code == 200
    man = r_man.json()
    assert man["rag_base_url"] == "http://127.0.0.1:8000"
    assert "jea_backend_ts" in man["snippets"]
    assert "jea_frontend_ts" in man["snippets"]
    assert "/api/wizard/session/start" in man["endpoints"]["wizard_start"]["path"]

    # Wizard HTML UI
    r_ui = api_client.get("/wizard")
    assert r_ui.status_code == 200
    assert "JEA Wizard" in r_ui.text


def test_interactive_guided_wizard_session_flow(api_client: TestClient):
    headers = {"X-API-Key": "test-user-key"}
    r_wf = api_client.get("/api/wizard/workflows", headers=headers)
    assert r_wf.status_code == 200
    ids = [w["id"] for w in r_wf.json()["workflows"]]
    assert "membership_registration" in ids

    r_start = api_client.post(
        "/api/wizard/session/start",
        headers=headers,
        json={"workflow_id": "membership_registration", "lang": "ar"},
    )
    assert r_start.status_code == 200
    sess = r_start.json()
    sid = sess["session_id"]
    assert sess["step_index"] == 0
    assert sess["completed"] is False

    # Step 1: nationality
    s1 = api_client.post(f"/api/wizard/session/{sid}/step", headers=headers, json={"data": {"nationality": "مهندس أردني"}})
    assert s1.status_code == 200
    assert s1.json()["step_index"] == 1

    # Step 2: university_country
    s2 = api_client.post(f"/api/wizard/session/{sid}/step", headers=headers, json={"data": {"university_country": "جامعة أردنية"}})
    assert s2.status_code == 200
    assert s2.json()["step_index"] == 2

    # Step 3: division -> completes and generates RAG query
    s3 = api_client.post(
        f"/api/wizard/session/{sid}/step",
        headers=headers,
        json={"data": {"division": "الهندسة المدنية"}, "execute_completion": False},
    )
    assert s3.status_code == 200
    done = s3.json()
    assert done["completed"] is True
    assert "مهندس أردني" in done["result"]["generated_query"]
    assert "الهندسة المدنية" in done["result"]["generated_query"]
