"""The live page: the transcript as the call happens, and the controls.

The server listens on 127.0.0.1 only. Every request must carry the token
from the address that the server prints, so that another web page in the same
browser cannot send instructions to the agent.
"""

import json
import secrets
from importlib.resources import files

from aiohttp import web

from .conversation import Conversation
from .events import EventBus

_CONVERSATION = web.AppKey("conversation", Conversation)
_EVENTS = web.AppKey("events", EventBus)
_TOKEN = web.AppKey("token", str)


@web.middleware
async def _token_check(request: web.Request, handler):
    token = request.app[_TOKEN]
    given = request.query.get("token") or request.headers.get("X-Token", "")
    if not secrets.compare_digest(given, token):
        raise web.HTTPForbidden(text="Missing or wrong token")
    origin = request.headers.get("Origin")
    if origin is not None and origin != f"http://{request.host}":
        raise web.HTTPForbidden(text="Request from another site")
    return await handler(request)


async def _page(request: web.Request) -> web.Response:
    html = files("voice_agent").joinpath("page.html").read_text()
    return web.Response(text=html.replace("{{TOKEN}}", request.app[_TOKEN]),
                        content_type="text/html")


async def _events(request: web.Request) -> web.StreamResponse:
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream",
                                           "Cache-Control": "no-store"})
    await response.prepare(request)
    events = request.app[_EVENTS]
    queue = events.subscribe()
    try:
        while True:
            event = await queue.get()
            await response.write(f"data: {json.dumps(event)}\n\n".encode())
    except (ConnectionResetError, ConnectionError):
        pass
    finally:
        events.unsubscribe(queue)
    return response


async def _instruction(request: web.Request) -> web.Response:
    body = await request.json()
    text = str(body.get("text", "")).strip()
    if not text:
        raise web.HTTPBadRequest(text="Empty instruction")
    request.app[_CONVERSATION].instruct(text)
    return web.json_response({"ok": True})


async def _control(request: web.Request) -> web.Response:
    conversation = request.app[_CONVERSATION]
    match request.match_info["action"]:
        case "pause":
            conversation.pause()
        case "resume":
            conversation.resume()
        case "hangup":
            conversation.hang_up()
        case _:
            raise web.HTTPNotFound()
    return web.json_response({"ok": True})


def app_create(conversation: Conversation, events: EventBus,
               token: str) -> web.Application:
    """Return the web application for one call."""
    app = web.Application(middlewares=[_token_check])
    app[_CONVERSATION] = conversation
    app[_EVENTS] = events
    app[_TOKEN] = token
    app.add_routes([web.get("/", _page), web.get("/events", _events),
                    web.post("/instruction", _instruction),
                    web.post("/control/{action}", _control)])
    return app
