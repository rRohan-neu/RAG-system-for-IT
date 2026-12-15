"""Local server for the incident KB assistant.

    uvicorn app:app --port 8000

http://localhost:8000              one page with three views: dashboard, agent screen, employee chat
http://localhost:8000/v1           OpenAI-compatible endpoint; add it to Open WebUI as a connection
"""
import json
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

import interaction_log as ilog
import rag_pipeline as rag
from simulator import CATS, KB_CATEGORY, SUGGEST_MIN, sim

MODEL_ID = "incident-kb"                    # kept for older Open WebUI settings (agent style)
MODELS = {"incident-kb-agent": "agent", "incident-kb-employee": "employee", MODEL_ID: "agent"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    ilog.purge_old()                                                 # keep 90 days of interaction logs
    threading.Thread(target=sim.run_forever, daemon=True).start()   # simulated calls keep flowing
    yield


app = FastAPI(title="Incident KB assistant", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------------------------------------------------------------- agent screen
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


class TicketText(BaseModel):
    short_description: str = ""
    description: str = ""


def ticket_query(t: TicketText) -> str:
    # The headline is the strongest signal, so it is repeated; details refine it.
    sd, desc = t.short_description.strip(), t.description.strip()
    return f"{sd}. {sd}. {desc}" if desc else sd


@app.post("/suggest")
def suggest(t: TicketText):
    """Top KB articles for what the agent has typed so far. Fast: retrieval only, no LLM."""
    t0 = time.perf_counter()
    matches = safe_search(ticket_query(t), top=3)
    confident = [m for m in matches if m["confident"]]
    possible = None if confident else (matches[0] if matches else None)
    ilog.log("agent", "suggest" if confident else "no_match", ticket_query(t), kb=[m["kb"] for m in confident],
             scores=[m["score"] for m in confident], started=t0)
    return {"matches": confident, "possible": possible, "best_unconfident": possible,
            "threshold": rag.active_threshold()}


@app.get("/kb/{kb_id}")
def kb_article(kb_id: str):
    a = rag.get_article(kb_id)
    if not a:
        raise HTTPException(404, f"{kb_id} not found")
    return a


@app.get("/api/kb/{kb_id}/easy-steps")
def kb_easy_steps(kb_id: str):
    """Plain-language steps for employees, written by the local LLM (cached per article)."""
    if not rag.get_article(kb_id):
        raise HTTPException(404, f"{kb_id} not found")
    try:
        return {"kb": kb_id, "steps": rag.easy_steps(kb_id)}
    except Exception as e:                       # usually Ollama not running or the model not pulled
        raise HTTPException(503, f"Couldn't write simple steps: {e}")


@app.post("/answer")
def answer(t: TicketText):
    """AI-written steps for the agent, grounded in the matching articles ('Summarize the fix' button)."""
    t0 = time.perf_counter()
    text, matches = rag.answer(ticket_query(t), audience="agent")
    ilog.log("agent", "answer" if matches else "no_match_or_safety", ticket_query(t), kb=[m["kb"] for m in matches],
             model=rag.CHAT_MODEL if matches else None, started=t0)
    return {"answer": text, "sources": [m["kb"] for m in matches]}


# ---------------------------------------------------------------- shared helpers
def safe_search(text, top=3):
    """KB search that explains itself if the index hasn't been built yet."""
    try:
        return rag.search_articles(text, top=top)
    except SystemExit as e:                     # get_store() exits when Chroma_store is missing
        raise HTTPException(503, str(e))


# Workaround lines that are for IT staff (other teams, approvals, admin tools), not for employees.
IT_ONLY = re.compile(r"approv|desktop support|\bsecurity\b(?!\s+(?:warning|questions))|\biam\b|network operations|"
                     r"application support|\badmin|service owner|application owner|downstream|service desk|"
                     r"do not request|never give|sync jobs|scheduled jobs|business users|loaner|exclusion|hosts-file", re.I)


def employee_workarounds(lines):
    out = []
    for w in lines:
        w = re.sub(r"^(?:have|let) the user\s+|^the user can\s+", "", w.strip(), flags=re.I)
        if w and not IT_ONLY.search(w):
            out.append(w[0].upper() + w[1:])
    return out


def employee_view(match):
    """What an employee may see: the article title and the workarounds they can do themselves."""
    a = rag.get_article(match["kb"]) or {"sections": {}}
    return {"kb": match["kb"], "title": match["title"], "score": match["score"],
            "workarounds": employee_workarounds(a["sections"].get("Workarounds if the steps do not work", []))}


# ---------------------------------------------------------------- dashboard (simulation)
class Control(BaseModel):
    action: str
    region: str | None = None
    category: str | None = None
    speed: int | None = None


@app.get("/api/state")
def state():
    return sim.state()


@app.post("/api/control")
def control(c: Control):
    sim.control(c.action, c.region, c.category, c.speed)
    if c.action in ("approve_banner", "withdraw_banner"):            # H1 approvals go in the audit log
        ilog.log("dashboard", "banner_published" if c.action == "approve_banner" else "banner_withdrawn",
                 office=c.region, approver="incident manager (no login in the prototype)")
    return sim.state()


@app.get("/api/regions/{region}/calls")
def region_calls(region: str):
    return sim.recent_calls(region)


# ---------------------------------------------------------------- employee chat
class ChatIn(BaseModel):
    region: str
    message: str = ""
    conversation_id: str | None = None


@app.get("/api/regions/{region}/chat-suggestions")
def chat_suggestions(region: str):
    """What employees in an office see: a known-issue or resolved notice, top questions, and KB workarounds.
    Refreshed every 15 simulated minutes, or right away when the office's status or outage changes."""
    snap = sim.snap["regions"].get(region)
    if snap is None:
        raise HTTPException(404, f"Unknown region {region}")
    inc = sim.incidents.get(region)
    approved = region in sim.banners             # H1: a person must publish the notice before employees see it
    key = (snap["level"], snap["lead"], inc and inc["status"], approved)
    cached = sim.suggest_cache.get(region)
    fresh = cached and sim.minute - cached["at"] < SUGGEST_MIN
    if fresh and cached["key"] == key:
        return cached["payload"]

    # A simulated outage (ongoing or resolved) decides the topic; otherwise the busiest or spiking topic does.
    if inc:
        focus = inc["cat"]
    elif snap["level"] > 0:
        focus = snap["lead"]
    else:
        focus = max(snap["cats"], key=lambda x: x["obs"])["c"] if snap["cats"] else None
    questions = [q["text"] for q in sim.top_questions(region, focus if (inc or snap["level"] > 0) else None)]
    on_topic = [q for q in questions if q in CATS.get(focus, (0, []))[1]]
    query = " ".join(CATS.get(focus, (0, []))[1] + on_topic) or " ".join(questions)
    fixes = [employee_view(m) for m in safe_search(query, top=3) if m["confident"]] if query else []

    notice = None
    if not approved:
        pass
    elif inc and inc["status"] == "ongoing":
        notice = {"status": "ongoing", "text": f"Known issue: {inc['cat']} problems in {region} since {inc['started']}. "
                  "The IT team is working on it, so you may not need to wait for an agent. Try the steps below first."}
    elif inc:
        notice = {"status": "resolved", "text": f"Resolved: the {inc['cat']} problem in {region} was fixed at {inc['ended']}. "
                  "If you're still affected, close and reopen the app or restart your device, then try the steps below. "
                  "Contact IT if it continues."}
    payload = {"asOf": sim.clock(), "next": sim.clock(sim.minute + SUGGEST_MIN), "early": bool(fresh),
               "level": snap["level"], "focus": focus, "questions": questions, "fixes": fixes, "notice": notice,
               "banner": notice["text"] if notice else None}
    sim.suggest_cache[region] = {"at": sim.minute, "key": key, "payload": payload}
    return payload


@app.post("/api/chat")
def chat_message(c: ChatIn):
    t0 = time.perf_counter()
    q, fixed, notes = rag.check_request(c.message)
    note = rag.CREDENTIAL_NOTE if "credential_removed" in notes else None
    if fixed:                                    # sensitive or instruction-only: fixed reply, no articles
        ilog.log("chat", f"safety:{fixed}", c.message, c.region, started=t0, conversation_id=c.conversation_id, checks=notes)
        return {"fixes": [], "not_covered": False, "safety": rag.SAFETY_REPLIES[fixed]["employee"], "note": note}
    matches = [m for m in safe_search(q, top=3) if m["confident"]]
    ilog.log("chat", "fixes" if matches else "not_covered", c.message, c.region, kb=[m["kb"] for m in matches],
             scores=[m["score"] for m in matches], started=t0, conversation_id=c.conversation_id, checks=notes)
    return {"fixes": [employee_view(m) for m in matches], "not_covered": not matches, "note": note}


@app.post("/api/chat/explain")
def chat_explain(c: ChatIn):
    """Plain-language steps for an employee. The audience is set here by the server, not by the browser."""
    t0 = time.perf_counter()
    text, matches = rag.answer(c.message, audience="employee")
    ilog.log("chat", "explain" if matches else "no_match_or_safety", c.message, c.region, kb=[m["kb"] for m in matches],
             model=rag.CHAT_MODEL if matches else None, started=t0, conversation_id=c.conversation_id)
    return {"answer": text, "sources": [m["kb"] for m in matches]}


class ContactIn(BaseModel):
    region: str
    text: str
    source: str = "chat"            # "chat" (employee asked for an agent) or "agent" (ticket submitted)
    caller: str = ""


@app.post("/api/contact")
def contact(c: ContactIn):
    """A real contact from the chat or the agent screen; it counts toward the dashboard."""
    top = safe_search(c.text, top=1)
    category = KB_CATEGORY.get(top[0]["kb"], "Other") if top and top[0]["confident"] else "Other"
    who = c.caller.strip() or ("Employee via chat" if c.source == "chat" else "Ticket from agent screen")
    sim.add_call(c.region, category, c.text.strip()[:160], user=who, source=c.source)
    ilog.log(c.source, "handoff_to_agent" if c.source == "chat" else "ticket_submitted", c.text, c.region,
             kb=[top[0]["kb"]] if top and top[0]["confident"] else [], category=category)
    snap = sim.snap["regions"].get(c.region, {})
    return {"category": category, "kb": top[0]["kb"] if top and top[0]["confident"] else None,
            "queue_wait_min": round(2 + snap.get("total", 0) * 0.5)}


# ---------------------------------------------------------------- Open WebUI (OpenAI-compatible)
@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": m, "object": "model", "created": 0, "owned_by": "local"}
                                       for m in ("incident-kb-agent", "incident-kb-employee")]}


class ChatRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[dict]
    stream: bool = False


def _text(content) -> str:
    if isinstance(content, list):                       # newer clients send a list of parts
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def _chunk(cid, text=None, finish=None):
    delta = {"content": text} if text is not None else {}
    return "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                                  "model": MODEL_ID, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"


@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    user_msgs = [_text(m.get("content")) for m in req.messages if m.get("role") == "user"]
    question = user_msgs[-1] if user_msgs else ""

    # Open WebUI sends its own housekeeping prompts (chat titles, tags, follow-ups).
    # Answer those with the plain model, without searching the KB.
    housekeeping = question.lstrip().startswith("### Task:")
    t0 = time.perf_counter()
    audience = MODELS.get(req.model, "agent")
    cid = "chatcmpl-" + uuid.uuid4().hex[:12]

    if req.stream:
        def gen():
            if housekeeping:
                for piece in rag.get_llm().stream(question):
                    yield _chunk(cid, piece.content)
            else:
                for piece in rag.stream_answer(question, audience):
                    yield _chunk(cid, piece)
                ilog.log("open_webui", "answer_streamed", question, model=rag.CHAT_MODEL, started=t0, audience=audience)
            yield _chunk(cid, finish="stop")
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    if housekeeping:
        text = rag.get_llm().invoke(question).content
    else:
        text, matches = rag.answer(question, audience)
        ilog.log("open_webui", "answer" if matches else "no_match_or_safety", question, kb=[m["kb"] for m in matches],
                 model=rag.CHAT_MODEL if matches else None, started=t0, audience=audience)
        if matches:
            text += "\n\nSources: " + ", ".join(f"{m['kb']} {m['title']}" for m in matches)
    return {"id": cid, "object": "chat.completion", "created": int(time.time()), "model": MODEL_ID,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}
