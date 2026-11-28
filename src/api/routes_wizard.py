"""Dynamic Setup Wizard, Runtime Config, Localization, Flows & JEA Integration APIs."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import requests
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from src.api.dependencies import verify_admin_key, verify_user_key
from src.assistant.flows import HANDOFF, NEEDS_CONFIRMATION, PUBLISHED, get_flow_library
from src.core.dynamic_config import (
    delete_localization_override,
    delete_workflow,
    get_all_localization,
    get_all_settings,
    get_setting,
    list_workflows,
    reset_settings,
    update_localization,
    update_settings,
    upsert_workflow,
    wizard_sessions,
)

logger = logging.getLogger("api.routes_wizard")
router = APIRouter()


# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------
class ConfigUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    updates: Dict[str, Any] = Field(default_factory=dict)
    mark_step_completed: Optional[str] = None
    setup_completed: Optional[bool] = None


class ConfigResetRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    keys: Optional[List[str]] = None
    section: Optional[str] = None


class TestConnectionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    target: str = "all"  # "jea_backend" | "jea_internal_api" | "llm" | "all"
    url_override: Optional[str] = None


class LocalizationUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    updates: Dict[str, Dict[str, str]] = Field(default_factory=dict)


class CustomFlowRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    code: str
    title: str
    status: str = PUBLISHED
    section: str = "مسارات مخصصة"
    turns: List[List[str]] = Field(default_factory=list)
    handoff_to: str = ""
    handoff_payload: str = ""


class WorkflowUpsertRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    title_ar: str
    title_en: str = ""
    description_ar: str = ""
    description_en: str = ""
    category: str = "general"
    completion_action: str = "rag_query"
    completion_query_template: Optional[str] = None
    steps: List[Dict[str, Any]]


class WizardSessionStartRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    workflow_id: str
    lang: str = "ar"
    user: Optional[Dict[str, Any]] = None


class WizardStepSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    data: Dict[str, Any] = Field(default_factory=dict)
    execute_completion: bool = False


# ---------------------------------------------------------------------------
# 1. System Setup & Dynamic Config APIs (Admin)
# ---------------------------------------------------------------------------
@router.get("/api/wizard/config", dependencies=[Depends(verify_admin_key)])
def get_wizard_config():
    return get_all_settings(mask_secrets=True)


@router.put("/api/wizard/config", dependencies=[Depends(verify_admin_key)])
def put_wizard_config(req: ConfigUpdateRequest):
    try:
        return update_settings(
            req.updates,
            mark_step_completed=req.mark_step_completed,
            setup_completed=req.setup_completed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/api/wizard/config/reset", dependencies=[Depends(verify_admin_key)])
def post_wizard_config_reset(req: ConfigResetRequest):
    return reset_settings(keys=req.keys, section=req.section)


@router.post("/api/wizard/test-connection", dependencies=[Depends(verify_admin_key)])
def test_connection(req: TestConnectionRequest):
    """Probe connectivity to JEA Backend, JEA Internal API, and/or LLM server."""
    targets = ["jea_backend", "jea_internal_api", "llm"] if req.target == "all" else [req.target]
    results: Dict[str, Dict[str, Any]] = {}

    for tgt in targets:
        if tgt == "jea_backend":
            base = (req.url_override or get_setting("jea_backend_url", "")).rstrip("/")
            url = f"{base}/api/v1/health" if base else ""
            headers = {"x-internal-token": str(get_setting("internal_bypass_token", ""))}
        elif tgt == "jea_internal_api":
            base = (req.url_override or get_setting("jea_api_base_url", "")).rstrip("/")
            url = f"{base}/api/OfficesDirectory/GetOfficesData?p_eng_key=0" if base else ""
            headers = {
                "Authorization": f"Bearer {get_setting('jea_api_token', '')}",
                "client_security": str(get_setting("jea_client_security", "")),
            }
        elif tgt == "llm":
            base = (req.url_override or get_setting("llm_base_url", "")).rstrip("/")
            url = f"{base}/models" if base else ""
            headers = {}
        else:
            results[tgt] = {"ok": False, "error": f"Unknown target '{tgt}'"}
            continue

        if not base:
            results[tgt] = {"ok": False, "url": "", "error": "URL not configured"}
            continue

        try:
            resp = requests.get(url, headers=headers, timeout=5)
            results[tgt] = {
                "ok": resp.status_code < 500,
                "status_code": resp.status_code,
                "url": url,
            }
        except Exception as exc:  # noqa: BLE001
            results[tgt] = {"ok": False, "url": url, "error": str(exc)}

    return {"results": results}


# ---------------------------------------------------------------------------
# 2. Dynamic Localization & Copy APIs (Admin)
# ---------------------------------------------------------------------------
@router.get("/api/wizard/localization", dependencies=[Depends(verify_admin_key)])
def get_wizard_localization():
    return get_all_localization()


@router.put("/api/wizard/localization", dependencies=[Depends(verify_admin_key)])
def put_wizard_localization(req: LocalizationUpdateRequest):
    return update_localization(req.updates)


@router.delete("/api/wizard/localization/{key}", dependencies=[Depends(verify_admin_key)])
def delete_wizard_localization_key(key: str):
    return delete_localization_override(key)


# ---------------------------------------------------------------------------
# 3. Dynamic Flows / Scenarios & Routing APIs (Admin)
# ---------------------------------------------------------------------------
@router.get("/api/wizard/flows", dependencies=[Depends(verify_admin_key)])
def list_wizard_flows(
    section: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
):
    lib = get_flow_library()
    flows = lib.book.flows
    if section:
        flows = [f for f in flows if section.lower() in f.section.lower()]
    if status:
        flows = [f for f in flows if f.status == status]
    if search:
        q = search.strip().lower()
        flows = [f for f in flows if q in f.code.lower() or q in f.title.lower() or q in f.section.lower()]

    return {
        "total": len(flows),
        "departments": lib.book.departments(),
        "routing": lib.book.routing(),
        "statuses": [PUBLISHED, NEEDS_CONFIRMATION, HANDOFF],
        "flows": [
            {
                "code": f.code,
                "title": f.title,
                "status": f.status,
                "section": f.section,
                "kind": f.kind,
                "turns": f.turns,
                "handoff_to": f.handoff_to,
                "handoff_payload": f.handoff_payload,
            }
            for f in flows[:limit]
        ],
    }


@router.post("/api/wizard/flows", dependencies=[Depends(verify_admin_key)])
def upsert_wizard_flow(req: CustomFlowRequest):
    if req.status not in (PUBLISHED, NEEDS_CONFIRMATION, HANDOFF):
        raise HTTPException(status_code=400, detail="Invalid flow status")
    lib = get_flow_library()
    flow = lib.save_custom_flow(req.model_dump())
    return {
        "status": "saved",
        "flow": {
            "code": flow.code,
            "title": flow.title,
            "status": flow.status,
            "section": flow.section,
            "turns": flow.turns,
            "handoff_to": flow.handoff_to,
            "handoff_payload": flow.handoff_payload,
        },
    }


@router.delete("/api/wizard/flows/{code}", dependencies=[Depends(verify_admin_key)])
def delete_wizard_flow(code: str):
    lib = get_flow_library()
    if not lib.delete_custom_flow(code):
        raise HTTPException(status_code=404, detail="Custom flow not found")
    return {"status": "deleted", "code": code}


@router.post("/api/wizard/flows/reload", dependencies=[Depends(verify_admin_key)])
def reload_wizard_flows():
    lib = get_flow_library()
    lib.reload(force=True)
    return {"status": "reloaded", "total_flows": len(lib.book.flows)}


# ---------------------------------------------------------------------------
# 4. Interactive Guided Wizards (User + Admin)
# ---------------------------------------------------------------------------
@router.get("/api/wizard/workflows", dependencies=[Depends(verify_user_key)])
def get_workflows():
    return {"workflows": list_workflows()}


@router.post("/api/wizard/workflows", dependencies=[Depends(verify_admin_key)])
def create_or_update_workflow(req: WorkflowUpsertRequest):
    try:
        wf = upsert_workflow(req.model_dump())
        return {"status": "saved", "workflow": wf}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.delete("/api/wizard/workflows/{workflow_id}", dependencies=[Depends(verify_admin_key)])
def remove_workflow(workflow_id: str):
    if not delete_workflow(workflow_id):
        raise HTTPException(status_code=404, detail="Custom workflow not found")
    return {"status": "deleted", "id": workflow_id}


@router.post("/api/wizard/session/start", dependencies=[Depends(verify_user_key)])
def start_wizard_session(req: WizardSessionStartRequest):
    try:
        return wizard_sessions.start(req.workflow_id, lang=req.lang, user_context=req.user)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/api/wizard/session/{session_id}", dependencies=[Depends(verify_user_key)])
def get_wizard_session(session_id: str):
    try:
        return wizard_sessions.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/api/wizard/session/{session_id}/step", dependencies=[Depends(verify_user_key)])
def submit_wizard_step(session_id: str, req: WizardStepSubmitRequest):
    try:
        state = wizard_sessions.submit_step(session_id, req.data)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if state["completed"] and state.get("result") is None:
        action = state.get("completion_action")
        answers = state.get("answers", {})
        if action == "rag_query" and state.get("completion_query_template"):
            try:
                generated_query = state["completion_query_template"].format(**answers)
            except Exception:
                generated_query = " ".join(str(v) for v in answers.values())
            result: Dict[str, Any] = {"generated_query": generated_query}
            if req.execute_completion:
                from src.api.routes_chat import get_chatbot
                bot = get_chatbot()
                result["chat_response"] = bot.answer(
                    query=generated_query,
                    session_id=session_id,
                    lang=state.get("lang", "ar"),
                )
            wizard_sessions.set_result(session_id, result)
            state["result"] = result
        elif action == "create_ticket" and req.execute_completion:
            from src.services.backend_client import BackendTicketingClient
            client = BackendTicketingClient()
            ticket_res = client.create_internal_ticket(
                title=str(answers.get("title") or "طلب عبر معالج المساعد الذكي"),
                content=str(answers.get("content") or ""),
                user_phone=answers.get("user_phone"),
                user_name=answers.get("user_name"),
                session_id=session_id,
                service_category_id=answers.get("department"),
            )
            wizard_sessions.set_result(session_id, {"ticket": ticket_res})
            state["result"] = {"ticket": ticket_res}

    return state


# ---------------------------------------------------------------------------
# 5. Public Branding & JEA Backend/Frontend Integration Copy (Dev Paths)
# ---------------------------------------------------------------------------
@router.get("/api/wizard/branding")
def get_public_branding():
    """Public endpoint for JEA Frontend to fetch live branding & contact info."""
    return {
        "assistant_name_ar": get_setting("assistant_name_ar"),
        "assistant_name_en": get_setting("assistant_name_en"),
        "welcome_subtitle_ar": get_setting("welcome_subtitle_ar"),
        "welcome_subtitle_en": get_setting("welcome_subtitle_en"),
        "jea_portal_url": get_setting("jea_portal_url"),
        "jea_general_phone": get_setting("jea_general_phone"),
        "ticketing_enabled": get_setting("ticketing_enabled"),
    }


@router.get("/api/wizard/integration-manifest", dependencies=[Depends(verify_user_key)])
def get_integration_manifest(request: Request):
    """Returns dev/prod API paths and ready-to-copy snippets for JEA Backend & Frontend."""
    configured_url = str(get_setting("dev_api_public_url", "") or "").rstrip("/")
    req_base = str(request.base_url).rstrip("/")
    rag_base = configured_url or req_base or "http://localhost:8000"
    jea_backend = str(get_setting("jea_backend_url", "http://localhost:3000")).rstrip("/")

    endpoints = {
        "chat": {"method": "POST", "path": "/api/chat", "url": f"{rag_base}/api/chat", "auth": "X-API-Key or x-internal-token"},
        "chat_stream": {"method": "POST", "path": "/api/chat/stream", "url": f"{rag_base}/api/chat/stream", "auth": "X-API-Key or x-internal-token"},
        "search": {"method": "POST", "path": "/api/search", "url": f"{rag_base}/api/search", "auth": "X-API-Key or x-internal-token"},
        "branding": {"method": "GET", "path": "/api/wizard/branding", "url": f"{rag_base}/api/wizard/branding", "auth": "public"},
        "workflows": {"method": "GET", "path": "/api/wizard/workflows", "url": f"{rag_base}/api/wizard/workflows", "auth": "X-API-Key or x-internal-token"},
        "wizard_start": {"method": "POST", "path": "/api/wizard/session/start", "url": f"{rag_base}/api/wizard/session/start", "auth": "X-API-Key or x-internal-token"},
        "wizard_step": {"method": "POST", "path": "/api/wizard/session/{session_id}/step", "url": f"{rag_base}/api/wizard/session/{{session_id}}/step", "auth": "X-API-Key or x-internal-token"},
        "wizard_config": {"method": "GET/PUT", "path": "/api/wizard/config", "url": f"{rag_base}/api/wizard/config", "auth": "Admin X-API-Key"},
        "wizard_localization": {"method": "GET/PUT", "path": "/api/wizard/localization", "url": f"{rag_base}/api/wizard/localization", "auth": "Admin X-API-Key"},
        "wizard_flows": {"method": "GET/POST", "path": "/api/wizard/flows", "url": f"{rag_base}/api/wizard/flows", "auth": "Admin X-API-Key"},
        "wizard_ui": {"method": "GET", "path": "/wizard", "url": f"{rag_base}/wizard", "auth": "Browser UI"},
        "jea_backend_ticket_webhook": {"method": "POST", "path": "/api/v1/tickets/internal", "url": f"{jea_backend}/api/v1/tickets/internal", "auth": "x-internal-token"},
    }

    backend_copy_ts = f"""// JEA Backend (NestJS / TypeScript) — Dev & Prod RAG Client Config
export const JEA_RAG_CONFIG = {{
  baseUrl: process.env.RAG_BASE_URL || '{rag_base}',
  internalToken: process.env.INTERNAL_BYPASS_TOKEN || '<YOUR_INTERNAL_BYPASS_TOKEN>',
  endpoints: {{
    chat: '/api/chat',
    chatStream: '/api/chat/stream',
    search: '/api/search',
    workflows: '/api/wizard/workflows',
    wizardStart: '/api/wizard/session/start',
    wizardStep: (id: string) => `/api/wizard/session/${{id}}/step`,
  }},
}};

export async function forwardChatToRag(query: string, sessionId: string, user: Record<string, any>) {{
  const res = await fetch(`${{JEA_RAG_CONFIG.baseUrl}}${{JEA_RAG_CONFIG.endpoints.chat}}`, {{
    method: 'POST',
    headers: {{
      'Content-Type': 'application/json',
      'x-internal-token': JEA_RAG_CONFIG.internalToken,
    }},
    body: JSON.stringify({{ query, session_id: sessionId, user, channel: 'web' }}),
  }});
  if (!res.ok) throw new Error(`RAG error: ${{res.status}}`);
  return res.json();
}}"""

    frontend_copy_ts = f"""// JEA Frontend (React / Next.js / TypeScript) — Dev Paths & Wizard Client
export const RAG_API_BASE = process.env.NEXT_PUBLIC_RAG_API_URL || '{rag_base}';
export const RAG_USER_KEY = process.env.NEXT_PUBLIC_RAG_USER_KEY || '<USER_API_KEY>';

const ragHeaders = () => ({{
  'Content-Type': 'application/json',
  'X-API-Key': RAG_USER_KEY,
}});

export const getBranding = () =>
  fetch(`${{RAG_API_BASE}}/api/wizard/branding`).then((r) => r.json());

export const getWizards = () =>
  fetch(`${{RAG_API_BASE}}/api/wizard/workflows`, {{ headers: ragHeaders() }}).then((r) => r.json());

export const startWizard = (workflowId: string, lang: 'ar' | 'en' = 'ar') =>
  fetch(`${{RAG_API_BASE}}/api/wizard/session/start`, {{
    method: 'POST',
    headers: ragHeaders(),
    body: JSON.stringify({{ workflow_id: workflowId, lang }}),
  }}).then((r) => r.json());

export const submitWizardStep = (sessionId: string, data: Record<string, any>, executeCompletion = true) =>
  fetch(`${{RAG_API_BASE}}/api/wizard/session/${{sessionId}}/step`, {{
    method: 'POST',
    headers: ragHeaders(),
    body: JSON.stringify({{ data, execute_completion: executeCompletion }}),
  }}).then((r) => r.json());

export const sendChat = (query: string, sessionId: string, lang: 'ar' | 'en' = 'ar') =>
  fetch(`${{RAG_API_BASE}}/api/chat`, {{
    method: 'POST',
    headers: ragHeaders(),
    body: JSON.stringify({{ query, session_id: sessionId, lang }}),
  }}).then((r) => r.json());"""

    return {
        "rag_base_url": rag_base,
        "jea_backend_url": jea_backend,
        "endpoints": endpoints,
        "snippets": {
            "jea_backend_ts": backend_copy_ts,
            "jea_frontend_ts": frontend_copy_ts,
        },
    }


# ---------------------------------------------------------------------------
# 5b. Cron Task Management (Admin)
# ---------------------------------------------------------------------------
@router.get("/api/wizard/cron", dependencies=[Depends(verify_admin_key)])
def get_cron_status():
    """Return live cron task statuses and their current intervals."""
    try:
        from src.core.cronjob import get_cron_scheduler
        sched = get_cron_scheduler()
        tasks_out = {}
        for name, task in sched.tasks.items():
            tasks_out[name] = {
                "interval_sec": task.interval_sec,
                "description": task.description,
                "last_run": task.last_run,
                "enabled": sched.enabled,
            }
        return {"cron_enabled": sched.enabled, "tasks": tasks_out}
    except Exception as exc:
        return {"cron_enabled": False, "tasks": {}, "error": str(exc)}


@router.put("/api/wizard/cron", dependencies=[Depends(verify_admin_key)])
def update_cron_settings(body: Dict[str, Any] = Body(...)):
    """Update cron task intervals at runtime. Keys: cron_index_sync_interval_sec, etc."""
    allowed = {
        "cron_index_sync_interval_sec", "cron_cache_cleanup_interval_sec",
        "cron_health_check_interval_sec", "cron_ticket_sync_interval_sec",
        "cron_external_sync_interval_sec", "cron_enabled",
    }
    updates = {k: v for k, v in body.items() if k in allowed}
    if not updates:
        raise HTTPException(400, "No valid cron keys provided")
    result = update_settings(updates)
    return {"applied": result["applied"]}


# ---------------------------------------------------------------------------
# 5c. Moderation Management (Admin)
# ---------------------------------------------------------------------------
@router.get("/api/wizard/moderation", dependencies=[Depends(verify_admin_key)])
def get_moderation_settings():
    """Return current moderation config."""
    return {
        "moderation_enabled": get_setting("moderation_enabled", True),
        "moderation_max_message_length": get_setting("moderation_max_message_length", 4000),
        "moderation_extra_block_phrases": get_setting("moderation_extra_block_phrases", ""),
    }


@router.put("/api/wizard/moderation", dependencies=[Depends(verify_admin_key)])
def update_moderation_settings(body: Dict[str, Any] = Body(...)):
    """Update moderation settings at runtime."""
    allowed = {"moderation_enabled", "moderation_max_message_length", "moderation_extra_block_phrases"}
    updates = {k: v for k, v in body.items() if k in allowed}
    if not updates:
        raise HTTPException(400, "No valid moderation keys provided")
    result = update_settings(updates)
    return {"applied": result["applied"]}


# ---------------------------------------------------------------------------
# 6. Built-In System Setup & Dynamic Config Wizard UI (/wizard)
# ---------------------------------------------------------------------------
WIZARD_HTML = r"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>معالج الإعداد الديناميكي — نقابة المهندسين الأردنيين</title>
<style>
  :root { --bg:#0b1220; --card:#131c2e; --border:#24314d; --accent:#10b981; --accent2:#6366f1; --danger:#ef4444; --text:#f1f5f9; --muted:#94a3b8; }
  * { box-sizing:border-box; font-family:'Segoe UI',Tahoma,sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); }
  .wrap { max-width:1080px; margin:24px auto; padding:0 16px; }
  header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:18px; }
  h1 { font-size:1.35rem; margin:0; }
  .sub { color:var(--muted); font-size:.85rem; margin-top:4px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:16px; }
  .tabs { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:16px; }
  .tab { background:#1b263b; color:var(--muted); border:1px solid var(--border); padding:9px 14px; border-radius:8px; cursor:pointer; font-size:.86rem; }
  .tab.active { background:var(--accent2); color:#fff; border-color:var(--accent2); }
  .panel { display:none; }
  .panel.active { display:block; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(290px,1fr)); gap:12px; }
  label { display:block; font-size:.8rem; color:var(--muted); margin-bottom:4px; }
  input, select, textarea { width:100%; padding:9px 10px; background:#0b1220; color:var(--text); border:1px solid var(--border); border-radius:8px; font-size:.88rem; }
  textarea { min-height:85px; font-family:Consolas,monospace; }
  button { border:0; border-radius:8px; padding:9px 15px; font-size:.86rem; cursor:pointer; background:var(--accent); color:#042f2e; font-weight:600; }
  button.secondary { background:#1e293b; color:var(--text); border:1px solid var(--border); }
  button.danger { background:var(--danger); color:#fff; }
  .row { display:flex; gap:10px; align-items:end; flex-wrap:wrap; }
  .row > div { flex:1; min-width:220px; }
  .status { font-size:.85rem; margin-top:10px; min-height:1.2em; }
  .status.ok { color:var(--accent); } .status.err { color:var(--danger); }
  pre { background:#070c16; border:1px solid var(--border); border-radius:8px; padding:12px; overflow:auto; font-size:.8rem; direction:ltr; text-align:left; color:#cbd5e1; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:.72rem; background:#1e293b; color:var(--accent); }
  table { width:100%; border-collapse:collapse; font-size:.83rem; }
  th, td { text-align:right; padding:8px 6px; border-bottom:1px solid var(--border); }
  th { color:var(--muted); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>معالج الإعداد الديناميكي ونسخ التكامل (JEA Wizard)</h1>
      <div class="sub">إدارة روابط النقابة، النماذج، النصوص، السيناريوهات، ومسارات التطوير للـ Backend و Frontend</div>
    </div>
    <div class="row" style="flex:0 0 auto;">
      <a href="/admin" style="color:#94a3b8;font-size:.85rem;text-decoration:none;">لوحة الوثائق</a>
      <a href="/" style="color:#10b981;font-size:.85rem;text-decoration:none;">واجهة المحادثة</a>
    </div>
  </header>

  <div class="card">
    <div class="row">
      <div>
        <label>مفتاح الإدارة (X-API-Key)</label>
        <input type="password" id="adminKey" placeholder="أدخل ADMIN_API_KEY">
      </div>
      <button class="secondary" onclick="saveKey()">حفظ المفتاح</button>
      <button onclick="loadAll()">تحميل الإعدادات</button>
      <button class="secondary" onclick="testConn()">فحص الاتصال</button>
    </div>
    <div id="globalStatus" class="status"></div>
  </div>

  <div class="tabs">
    <button class="tab active" onclick="showTab('jea_backend', this)">1. خادم النقابة (JEA)</button>
    <button class="tab" onclick="showTab('llm', this)">2. النموذج والاسترجاع</button>
    <button class="tab" onclick="showTab('branding', this)">3. الهوية والنصوص</button>
    <button class="tab" onclick="showTab('flows', this)">4. السيناريوهات</button>
    <button class="tab" onclick="showTab('integration', this)">5. مسارات التطوير والنسخ</button>
    <button class="tab" onclick="showTab('cron', this)">6. الجدولة (Cron)</button>
    <button class="tab" onclick="showTab('moderation', this)">7. الإشراف (Moderation)</button>
  </div>

  <div id="panel-jea_backend" class="panel active card">
    <h3>إعدادات خادم النقابة والـ APIs الداخلية</h3>
    <div id="fields-jea_backend" class="grid"></div>
    <div style="margin-top:14px;" class="row">
      <button onclick="saveSection('jea_backend')">حفظ إعدادات النقابة</button>
      <button class="secondary" onclick="resetSection('jea_backend')">إعادة للافتراضي</button>
    </div>
  </div>

  <div id="panel-llm" class="panel card">
    <h3>إعدادات النموذج اللغوي والاسترجاع والميزات</h3>
    <div id="fields-llm" class="grid"></div>
    <h4 style="margin-top:16px;">مفتاح API للنموذج (LLM API Key)</h4>
    <div class="grid">
      <div><label>LLM API Key <span class="badge">secret</span></label>
        <input type="password" id="llmApiKeyField" placeholder="أدخل المفتاح ثم احفظ">
      </div>
    </div>
    <div style="margin-top:8px;"><button onclick="saveLlmApiKey()">حفظ مفتاح LLM</button></div>
    <h4 style="margin-top:16px;">الاسترجاع والكاش</h4>
    <div id="fields-retrieval" class="grid"></div>
    <h4 style="margin-top:16px;">الميزات والجدولة</h4>
    <div id="fields-features" class="grid"></div>
    <div style="margin-top:14px;" class="row">
      <button onclick="saveMulti(['llm','retrieval','features'])">حفظ إعدادات المحرك</button>
    </div>
  </div>

  <div id="panel-branding" class="panel card">
    <h3>الهوية البصرية ونصوص الردود (Localization)</h3>
    <div id="fields-branding" class="grid"></div>
    <div style="margin:12px 0;">
      <button onclick="saveSection('branding')">حفظ الهوية</button>
    </div>
    <hr style="border-color:var(--border);margin:16px 0;">
    <h4>تخصيص رسائل النظام (عربي / إنجليزي)</h4>
    <div id="locContainer">اضغط "تحميل الإعدادات" لعرض النصوص.</div>
  </div>

  <div id="panel-flows" class="panel card">
    <h3>السيناريوهات المخصصة ومسارات التحويل</h3>
    <div class="grid">
      <div><label>الرمز (Code)</label><input id="flCode" placeholder="مثال: CUST-01"></div>
      <div><label>العنوان</label><input id="flTitle" placeholder="عنوان السيناريو"></div>
      <div><label>القسم</label><input id="flSection" value="مسارات مخصصة"></div>
      <div><label>الحالة</label>
        <select id="flStatus">
          <option value="published">منشور على الموقع (published)</option>
          <option value="needs_confirmation">يلزم تأكيد النقابة (needs_confirmation)</option>
          <option value="handoff">تحويل لموظف (handoff)</option>
        </select>
      </div>
    </div>
    <div class="grid" style="margin-top:10px;">
      <div><label>سؤال العضو (مثال)</label><input id="flUserTurn" placeholder="كيف أجدد اشتراكي؟"></div>
      <div><label>رد المساعد المتوقع</label><input id="flBotTurn" placeholder="يمكنك التجديد عبر بوابة النقابة..."></div>
    </div>
    <div style="margin-top:10px;" class="row">
      <button onclick="saveCustomFlow()">إضافة / تحديث سيناريو</button>
      <button class="secondary" onclick="loadFlows()">تحديث القائمة</button>
    </div>
    <div id="flowsList" style="margin-top:14px;"></div>
  </div>

  <div id="panel-integration" class="panel card">
    <h3>مسارات التطوير وأكواد النسخ للـ Backend و Frontend</h3>
    <div style="margin-bottom:10px;">
      <button class="secondary" onclick="loadManifest()">توليد مسارات التطوير</button>
    </div>
    <div id="manifestOut"></div>
  </div>

  <div id="panel-cron" class="panel card">
    <h3>إدارة المهام المجدولة (Cron Tasks)</h3>
    <div id="cronStatus" style="margin-bottom:12px;color:var(--muted);">اضغط "تحميل" لعرض حالة المهام.</div>
    <div id="cronFields" class="grid"></div>
    <div style="margin-top:12px;" class="row">
      <button onclick="loadCron()">تحميل الحالة</button>
      <button onclick="saveCron()">حفظ الفترات</button>
    </div>
  </div>

  <div id="panel-moderation" class="panel card">
    <h3>إعدادات فلترة المحتوى (Moderation)</h3>
    <div class="grid">
      <div><label>تفعيل الفلتر</label>
        <select id="modEnabled">
          <option value="true">مفعل (true)</option>
          <option value="false">معطل (false)</option>
        </select>
      </div>
      <div><label>الحد الأقصى لطول الرسالة (حرف)</label>
        <input type="number" id="modMaxLen" value="4000" min="100" max="20000">
      </div>
    </div>
    <div style="margin-top:10px;">
      <label>عبارات حجب إضافية (مفصولة بفاصلة)</label>
      <textarea id="modExtraPhrases" rows="3" style="width:100%;background:var(--surface);color:var(--text);border:1px solid var(--border);border-radius:6px;padding:8px;" placeholder="كلمة1, كلمة2, ..."></textarea>
    </div>
    <div style="margin-top:12px;" class="row">
      <button onclick="loadModeration()">تحميل الإعدادات</button>
      <button onclick="saveModeration()">حفظ</button>
    </div>
  </div>
</div>

<script>
const $ = (id) => document.getElementById(id);
const keyInput = $('adminKey');
keyInput.value = localStorage.getItem('admin_api_key') || '';
let currentSections = {};

function saveKey() {
  localStorage.setItem('admin_api_key', keyInput.value.trim());
  setStatus('تم حفظ المفتاح.', 'ok');
}
function hdrs() {
  return { 'Content-Type': 'application/json', 'X-API-Key': keyInput.value.trim() };
}
function setStatus(msg, cls) {
  const s = $('globalStatus'); s.textContent = msg; s.className = 'status ' + (cls || '');
}
function showTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  $('panel-' + name).classList.add('active');
  btn.classList.add('active');
}
function esc(s) {
  return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}

function renderSection(secName) {
  const el = $('fields-' + secName);
  if (!el) return;
  const items = currentSections[secName] || [];
  el.innerHTML = items.map(item => {
    const val = item.value ?? '';
    if (item.type === 'boolean') {
      return `<div><label>${esc(item.label_ar)} <span class="badge">${esc(item.source)}</span></label>
        <select data-key="${esc(item.key)}">
          <option value="true" ${val === true ? 'selected' : ''}>مفعل (true)</option>
          <option value="false" ${val === false ? 'selected' : ''}>معطل (false)</option>
        </select></div>`;
    }
    const type = item.secret ? 'password' : (item.type === 'integer' || item.type === 'float' ? 'number' : 'text');
    const step = item.type === 'float' ? 'step="0.01"' : '';
    return `<div><label>${esc(item.label_ar)} <span class="badge">${esc(item.source)}</span></label>
      <input type="${type}" ${step} data-key="${esc(item.key)}" data-type="${esc(item.type)}" value="${esc(val)}"></div>`;
  }).join('');
}

async function loadAll() {
  setStatus('جاري التحميل...');
  try {
    const res = await fetch('/api/wizard/config', { headers: hdrs() });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    currentSections = data.sections || {};
    ['jea_backend','llm','retrieval','features','branding'].forEach(renderSection);
    await loadLocalization();
    await loadFlows();
    await loadManifest();
    setStatus('تم تحميل الإعدادات بنجاح.', 'ok');
  } catch (e) { setStatus('فشل التحميل: ' + e.message, 'err'); }
}

function collectSection(secName) {
  const updates = {};
  document.querySelectorAll(`#fields-${secName} [data-key]`).forEach(inp => {
    const k = inp.dataset.key;
    const t = inp.dataset.type;
    let v = inp.value;
    if (inp.tagName === 'SELECT') v = (v === 'true');
    else if (t === 'integer') v = parseInt(v, 10);
    else if (t === 'float') v = parseFloat(v);
    updates[k] = v;
  });
  return updates;
}

async function saveSection(secName) { return saveMulti([secName]); }
async function saveMulti(secs) {
  const updates = {};
  secs.forEach(s => Object.assign(updates, collectSection(s)));
  try {
    const res = await fetch('/api/wizard/config', {
      method: 'PUT', headers: hdrs(),
      body: JSON.stringify({ updates, mark_step_completed: secs[0] })
    });
    if (!res.ok) throw new Error(await res.text());
    setStatus('تم حفظ الإعدادات وتطبيقها فوراً.', 'ok');
    await loadAll();
  } catch (e) { setStatus('خطأ في الحفظ: ' + e.message, 'err'); }
}

async function resetSection(secName) {
  const res = await fetch('/api/wizard/config/reset', {
    method: 'POST', headers: hdrs(), body: JSON.stringify({ section: secName })
  });
  if (res.ok) { setStatus('تمت إعادة القسم للافتراضي.', 'ok'); await loadAll(); }
}

async function testConn() {
  setStatus('جاري فحص الاتصال...');
  const res = await fetch('/api/wizard/test-connection', {
    method: 'POST', headers: hdrs(), body: JSON.stringify({ target: 'all' })
  });
  const data = await res.json();
  const summary = Object.entries(data.results || {}).map(([k,v]) => `${k}: ${v.ok ? 'OK' : 'FAIL (' + (v.error || v.status_code) + ')'}`).join(' | ');
  setStatus(summary, 'ok');
}

async function loadLocalization() {
  const res = await fetch('/api/wizard/localization', { headers: hdrs() });
  if (!res.ok) return;
  const data = await res.json();
  const rows = (data.items || []).slice(0, 20).map(i => `
    <tr>
      <td><code>${esc(i.key)}</code></td>
      <td><input id="loc-ar-${esc(i.key)}" value="${esc(i.ar)}"></td>
      <td><input id="loc-en-${esc(i.key)}" value="${esc(i.en)}"></td>
      <td><button class="secondary" onclick="saveLoc('${esc(i.key)}')">حفظ</button></td>
    </tr>`).join('');
  $('locContainer').innerHTML = `<table><thead><tr><th>المفتاح</th><th>عربي</th><th>English</th><th></th></tr></thead><tbody>${rows}</tbody></table>`;
}

async function saveLoc(key) {
  const ar = $('loc-ar-' + key).value;
  const en = $('loc-en-' + key).value;
  const res = await fetch('/api/wizard/localization', {
    method: 'PUT', headers: hdrs(),
    body: JSON.stringify({ updates: { [key]: { ar, en } } })
  });
  if (res.ok) setStatus('تم تحديث النص: ' + key, 'ok');
}

async function loadFlows() {
  const res = await fetch('/api/wizard/flows?limit=25', { headers: hdrs() });
  if (!res.ok) return;
  const data = await res.json();
  $('flowsList').innerHTML = `<div>إجمالي السيناريوهات: <b>${data.total}</b> | الأقسام: ${(data.departments || []).length}</div>` +
    `<table><thead><tr><th>الرمز</th><th>العنوان</th><th>القسم</th><th>الحالة</th></tr></thead><tbody>` +
    (data.flows || []).map(f => `<tr><td>${esc(f.code)}</td><td>${esc(f.title)}</td><td>${esc(f.section)}</td><td>${esc(f.status)}</td></tr>`).join('') +
    `</tbody></table>`;
}

async function saveCustomFlow() {
  const body = {
    code: $('flCode').value.trim(),
    title: $('flTitle').value.trim(),
    section: $('flSection').value.trim(),
    status: $('flStatus').value,
    turns: [['member', $('flUserTurn').value.trim()], ['assistant', $('flBotTurn').value.trim()]]
  };
  const res = await fetch('/api/wizard/flows', { method: 'POST', headers: hdrs(), body: JSON.stringify(body) });
  if (res.ok) { setStatus('تم حفظ السيناريو.', 'ok'); await loadFlows(); }
  else setStatus('تعذر حفظ السيناريو.', 'err');
}

async function loadManifest() {
  const res = await fetch('/api/wizard/integration-manifest', { headers: hdrs() });
  if (!res.ok) return;
  const m = await res.json();
  const rows = Object.entries(m.endpoints || {}).map(([k, v]) =>
    `<tr><td><b>${esc(k)}</b></td><td><code>${esc(v.method)}</code></td><td><code>${esc(v.url)}</code></td><td>${esc(v.auth)}</td></tr>`).join('');
  $('manifestOut').innerHTML = `
    <table><thead><tr><th>الخدمة</th><th>Method</th><th>Dev/Prod URL</th><th>Auth</th></tr></thead><tbody>${rows}</tbody></table>
    <h4 style="margin-top:14px;">نسخة تكامل JEA Backend (TypeScript / NestJS)</h4>
    <pre>${esc(m.snippets.jea_backend_ts)}</pre>
    <h4 style="margin-top:14px;">نسخة تكامل JEA Frontend (React / Next.js)</h4>
    <pre>${esc(m.snippets.jea_frontend_ts)}</pre>`;
}
</script>
</body>
</html>
"""


@router.get("/wizard", response_class=HTMLResponse, include_in_schema=False)
def serve_wizard_ui():
    return WIZARD_HTML
