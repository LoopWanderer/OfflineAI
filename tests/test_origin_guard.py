"""KI-004: the app answers its own pages and scripts, and no other web page."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.main import app

WIPE = "/api/session/wipe"
BODY = {"product_id": "text_hub"}


def _post(host="127.0.0.1:8000", **headers):
    client = TestClient(app, base_url=f"http://{host}")
    return client.post(WIPE, json=BODY, headers={k.replace("_", "-"): v for k, v in headers.items()})


@pytest.mark.parametrize("origin", [
    "https://evil.example",
    "http://evil.example:8000",
    "http://localhost:3000",         # another program's page on this computer
    "http://127.0.0.1:8188",         # ComfyUI's
    "http://127.0.0.1.evil.example:8000",
    "https://127.0.0.1:8000@evil.example",
    "null",                          # a sandboxed frame, or a file
    "garbage",
])
def test_another_web_page_is_refused(origin):
    reply = _post(origin=origin)
    assert reply.status_code == 403
    assert reply.json()["detail"] == "This request came from another web page, so OFFLINE AI refused it."


def test_another_page_can_neither_upload_to_nor_clear_the_knowledge_base():
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    evil = {"Origin": "https://evil.example"}
    upload = client.post("/api/kb/add", files={"file": ("a.txt", b"planted", "text/plain")}, headers=evil)
    assert upload.status_code == 403
    assert client.post("/api/kb/clear", headers=evil).status_code == 403
    assert client.get("/api/kb/list").json()["documents"] == []


@pytest.mark.parametrize("host", [
    "127.0.0.1:8000", "localhost:8000", "[::1]:8000", "LOCALHOST:8000",
    "localhost:9123",                # an SSH tunnel on another port
    "localhost",
    "192.168.1.20:8000",             # OFFLINE_AI_HOST set to the machine's own address
])
def test_the_apps_own_pages_work_at_each_of_its_addresses(host):
    assert _post(host, origin=f"http://{host.lower()}").status_code == 200
    page = TestClient(app, base_url=f"http://{host}").get("/")
    assert page.status_code == 200 and "OFFLINE AI" in page.text


def test_a_script_that_sends_no_origin_works():
    assert _post().status_code == 200


def test_the_page_leave_wipe_works():
    # navigator.sendBeacon with a JSON blob, as frontend/js/session_wipe.js sends it.
    client = TestClient(app, base_url="http://localhost:8000")
    reply = client.post(WIPE, content=b'{"product_id": "text_hub"}', headers={
        "Content-Type": "application/json", "Origin": "http://localhost:8000",
        "Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "no-cors"})
    assert reply.status_code == 200
    # A browser set to hide where requests come from says "null" even for our page.
    assert _post(origin="null", sec_fetch_site="same-origin").status_code == 200
    assert _post(origin="null", sec_fetch_site="cross-site").status_code == 403


@pytest.mark.parametrize("path", ["/", "/api/kb/list"])
def test_a_site_that_points_its_own_name_at_this_computer_is_refused(path):
    client = TestClient(app, base_url="http://rebind.example:8000")
    reply = client.get(path, headers={"Origin": "http://rebind.example:8000"})
    assert reply.status_code == 403 and "not at 'rebind.example'" in reply.json()["detail"]
    assert client.get(path).status_code == 403  # a plain GET sends no Origin


def test_a_name_can_be_allowed(monkeypatch):
    monkeypatch.setattr(config, "ALLOWED_HOSTS", frozenset({"studio.lan"}))
    assert _post("studio.lan:8000", origin="http://studio.lan:8000").status_code == 200
    assert _post("studio.lan:8000", origin="http://evil.example").status_code == 403


def test_streamed_replies_still_arrive_in_pieces():
    # The guard must pass a stream through, not collect it.
    client = TestClient(app, base_url="http://127.0.0.1:8000")
    with client.stream("POST", "/api/dev/chat", json={"prompt": "hello there"},
                       headers={"Origin": "http://127.0.0.1:8000"}) as reply:
        assert reply.status_code == 200
        assert len(list(reply.iter_lines())) > 3
