"""
Regression tests for the AG-UI stream with a local model stub (no network).

They run the real app from main.py (middleware, patches, checkpointer and
endpoint). Only the chat model is replaced, so a successful model response
reaches the text streaming and regenerate code paths.
"""

import itertools
import json
import os
import uuid

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-used")
os.environ.setdefault("TAVILY_API_KEY", "tvly-test-not-used")


class StubChatModel(GenericFakeChatModel):
    """Fake chat model that streams one reply per call and accepts tools."""

    def bind_tools(self, tools, **kwargs):
        return self


def _replies():
    for n in itertools.count(1):
        yield AIMessage(content=f"stub reply number {n}")


@pytest.fixture(scope="module")
def client():
    import langchain.agents.factory as factory

    original = factory.init_chat_model
    factory.init_chat_model = lambda *a, **k: StubChatModel(messages=_replies())
    try:
        import main
    finally:
        factory.init_chat_model = original

    from fastapi.testclient import TestClient

    with TestClient(main.app) as c:
        yield c


def _run(client, thread_id, messages):
    body = {
        "threadId": thread_id,
        "runId": str(uuid.uuid4()),
        "state": {},
        "messages": messages,
        "tools": [],
        "context": [],
        "forwardedProps": {},
    }
    events = []
    with client.stream("POST", "/", json=body, headers={"accept": "text/event-stream"}) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[len("data: "):]))
    return events


def _assert_text_run(events):
    types = [e["type"] for e in events]
    errors = [e for e in events if e["type"] == "RUN_ERROR"]
    assert not errors, errors
    assert "TEXT_MESSAGE_START" in types
    chunks = [e for e in events if e["type"] == "TEXT_MESSAGE_CONTENT"]
    assert len(chunks) >= 2, types
    assert "TEXT_MESSAGE_END" in types
    assert types[-1] == "RUN_FINISHED", types
    text = "".join(c["delta"] for c in chunks)
    message_id = next(e["messageId"] for e in events if e["type"] == "TEXT_MESSAGE_START")
    return message_id, text


def test_successful_response_streams_text_and_finishes(client):
    events = _run(client, str(uuid.uuid4()), [{"id": "u1", "role": "user", "content": "hi"}])
    _, text = _assert_text_run(events)
    assert text.startswith("stub reply number")


def test_two_turns_then_edit_earlier_message_regenerates(client):
    thread_id = str(uuid.uuid4())
    first = [{"id": "u1", "role": "user", "content": "first question"}]
    a1_id, a1_text = _assert_text_run(_run(client, thread_id, first))

    second = first + [
        {"id": a1_id, "role": "assistant", "content": a1_text},
        {"id": "u2", "role": "user", "content": "second question"},
    ]
    _assert_text_run(_run(client, thread_id, second))

    # Same thread, same message id, new content: the adapter takes the
    # regenerate path (get_checkpoint_before_message + fork).
    edited = [{"id": "u1", "role": "user", "content": "first question, edited"}]
    _, text = _assert_text_run(_run(client, thread_id, edited))
    assert text.startswith("stub reply number")
