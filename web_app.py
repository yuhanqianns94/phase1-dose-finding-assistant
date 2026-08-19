from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from web_adapters import (
    chat_handle_user_message,
    current_trial_status,
    export_protocol,
    get_expected_user_input,
    get_experiment_records,
    start_trial,
    trial_step,
    update_and_run_oc,
    workflow_confirm_and_validate,
    workflow_user_turn,
)
from web_state import get_or_create_session


SESSION_COOKIE = "gpt_wrapper_web_session"

app = FastAPI(title="GPT Wrapper Web")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


def _ensure_session(request: Request):
    sid = request.cookies.get(SESSION_COOKIE)
    return get_or_create_session(sid)


def _template(
    request: Request,
    name: str,
    state,
    extra: Optional[Dict[str, Any]] = None,
) -> HTMLResponse:
    context: Dict[str, Any] = {
        "request": request,
        "session_id": state.session_id,
        "state": state,
        "last_assistant_reply": state.last_assistant_reply,
        "validated_config_json": json.dumps(state.validated_config, ensure_ascii=False, indent=2)
        if state.validated_config
        else "",
        "oc_config_json": json.dumps(state.oc_config, ensure_ascii=False, indent=2)
        if state.oc_config
        else "",
        "oc_result_json": json.dumps(state.oc_result, ensure_ascii=False, indent=2)
        if state.oc_result
        else "",
        "trial_status_json": json.dumps(current_trial_status(state), ensure_ascii=False, indent=2),
    }
    if extra:
        context.update(extra)
    response = templates.TemplateResponse(request=request, name=name, context=context)
    response.set_cookie(SESSION_COOKIE, state.session_id, httponly=True, samesite="lax")
    return response


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    state = _ensure_session(request)
    return _template(request, "chat.html", state)


@app.get("/workflow", response_class=HTMLResponse)
def workflow_page(request: Request):
    state = _ensure_session(request)
    return _template(request, "workflow.html", state)


@app.get("/oc", response_class=HTMLResponse)
def oc_page(request: Request):
    state = _ensure_session(request)
    return _template(request, "oc.html", state)


@app.get("/trial", response_class=HTMLResponse)
def trial_page(request: Request):
    state = _ensure_session(request)
    return _template(request, "trial.html", state)


@app.get("/result", response_class=HTMLResponse)
def result_page(request: Request):
    state = _ensure_session(request)
    return _template(request, "result.html", state)


@app.post("/api/workflow/message")
async def api_workflow_message(request: Request):
    state = _ensure_session(request)
    body = await request.json()
    try:
        result = workflow_user_turn(state, body.get("text", ""))
        return JSONResponse({"ok": True, "result": result})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.post("/api/workflow/confirm")
async def api_workflow_confirm(request: Request):
    state = _ensure_session(request)
    try:
        result = workflow_confirm_and_validate(state)
        return JSONResponse({"ok": True, "result": result})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.post("/api/oc/run")
async def api_oc_run(request: Request):
    state = _ensure_session(request)
    body = await request.json()
    payload = body if isinstance(body, dict) else {}
    try:
        result = update_and_run_oc(state, payload)
        return JSONResponse({"ok": True, "result": result})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.post("/api/trial/start")
async def api_trial_start(request: Request):
    state = _ensure_session(request)
    try:
        status = start_trial(state)
        return JSONResponse({"ok": True, "status": status})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.post("/api/trial/step")
async def api_trial_step(request: Request):
    state = _ensure_session(request)
    body = await request.json()
    payload = body if isinstance(body, dict) else {}
    try:
        result = trial_step(state, payload)
        return JSONResponse(result)
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.get("/new-session")
def new_session():
    response = RedirectResponse(url="/", status_code=302)
    response.delete_cookie(SESSION_COOKIE)
    return response


@app.get("/api/chat/history")
async def api_chat_history(request: Request):
    state = _ensure_session(request)
    return JSONResponse(
        {
            "ok": True,
            "messages": state.chat_messages,
            "stage": state.stage,
            "expected_input": get_expected_user_input(state),
            "records": get_experiment_records(state),
        }
    )


@app.post("/api/chat/send")
async def api_chat_send(request: Request):
    state = _ensure_session(request)
    body = await request.json()
    try:
        result = chat_handle_user_message(state, body.get("text", ""))
        result["expected_input"] = get_expected_user_input(state)
        result["records"] = get_experiment_records(state)
        return JSONResponse({"ok": True, "result": result})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


@app.post("/api/protocol/export")
async def api_protocol_export(request: Request):
    state = _ensure_session(request)
    result = export_protocol(state)
    if not result.get("ok"):
        return JSONResponse(result, status_code=400)
    return JSONResponse(
        {
            "ok": True,
            "filename": result["filename"],
            "download_url": "/api/protocol/download",
        }
    )


@app.get("/api/protocol/download")
async def api_protocol_download(request: Request):
    state = _ensure_session(request)
    if not state.protocol_path or not os.path.exists(state.protocol_path):
        return JSONResponse({"ok": False, "error": "No exported protocol file found for this session."}, status_code=404)
    filename = os.path.basename(state.protocol_path)
    return FileResponse(path=state.protocol_path, filename=filename, media_type="text/html")
