"""``select_turn_route``: a plugin picks the model for one turn; the next turn starts on the main one.

Real loopback providers (FakeLLMServer); assertions are on what each server actually received.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import hermes_cli.plugins as plugins_mod
from hermes_cli.plugins import VALID_HOOKS
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home


def _agent(main_url: str, toolset: str = "memory", **kw):
    return AIAgent(
        model="fake-model", provider="custom", base_url=main_url, api_key="sk-fake-e2e",
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[toolset], **kw,
    )


def _install(monkeypatch, decide):
    calls: list[dict] = []

    def invoke_hook(name, **kwargs):
        if name != "select_turn_route":
            return []
        calls.append(kwargs)
        result = decide(**kwargs)
        return [] if result is None else [result]

    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", invoke_hook)
    monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda name: name == "select_turn_route")
    return calls


def _home(tmp_path: Path, main_url: str, routed_url: str, context: int = 128000) -> Path:
    extra = ("custom_providers:\n  - name: routed\n"
             f"    base_url: {routed_url}\n    models:\n      routed-model:\n        context_length: {context}\n")
    return write_hermes_home(tmp_path / ".hermes", main_url, extra_config=extra)


def _route(url):
    return {"provider": "custom", "model": "routed-model", "base_url": url, "api_key": "sk-fake"}


def test_hook_is_registered():
    assert "select_turn_route" in VALID_HOOKS


_PLUGIN = """
import json, os
from pathlib import Path

def route(**kwargs):
    with open(Path(os.environ["HERMES_HOME"]) / "route-calls.jsonl", "a") as out:
        out.write(json.dumps(kwargs) + "\\n")
    if "route me" in kwargs["user_message"]:
        return json.loads(os.environ["TEST_ROUTE"])

def register(ctx):
    ctx.register_hook("select_turn_route", route)
"""


def _install_directory_plugin(home: Path, monkeypatch, route: dict) -> Path:
    """Write and enable a router plugin in *home* for real discovery; returns the file its calls land in."""
    plugin = home / "plugins" / "turn-router"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: turn-router\nversion: 0.0.1\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(_PLUGIN, encoding="utf-8")
    with (home / "config.yaml").open("a", encoding="utf-8") as config:
        config.write("plugins:\n  enabled: [turn-router]\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TEST_ROUTE", json.dumps(route))
    monkeypatch.setattr(plugins_mod, "_plugin_manager", plugins_mod.PluginManager())
    plugins_mod.discover_plugins(force=True)
    return home / "route-calls.jsonl"


def _system(request: dict) -> str:
    return next(m["content"] for m in request["messages"] if m["role"] == "system")


def test_directory_plugin_routes_one_turn_then_main_model_returns(tmp_path, monkeypatch):
    """A discovered plugin routes one turn; prompt, reasoning and model are the session's again after it."""
    with FakeLLMServer([Text("main one"), Text("main three")]) as main, FakeLLMServer([Text("routed")]) as routed:
        home = _home(tmp_path, main.base_url, routed.base_url)
        log = _install_directory_plugin(home, monkeypatch, {**_route(routed.base_url), "reasoning_effort": "low"})
        agent = _agent(main.base_url, reasoning_config={"enabled": True, "effort": "high"})
        efforts: list = []
        record = lambda *_a, **_k: efforts.append((agent.model, agent.reasoning_config["effort"]))
        for server in (main, routed):
            respond = server._next_main
            monkeypatch.setattr(server, "_next_main", lambda rec, respond=respond: (record(), respond(rec))[1])
        first = agent.run_conversation("plain question")
        second = agent.run_conversation("please route me", conversation_history=first["messages"])
        agent.run_conversation("plain again", conversation_history=second["messages"])

        before, after = main.main_requests()
        (during,) = routed.main_requests()
        assert [r["model"] for r in (before, during, after)] == ["fake-model", "routed-model", "fake-model"]
        assert efforts == [("fake-model", "high"), ("routed-model", "low"), ("fake-model", "high")]
        assert "routed-model" in _system(during) and _system(after) == _system(before)
        assert second["model"] == "routed-model"
        assert agent.model == "fake-model" and agent._fallback_activated is False
        calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        assert [c["user_message"] for c in calls] == ["plain question", "please route me", "plain again"]
        assert {c["session_model"] for c in calls} == {"fake-model"}


@pytest.mark.parametrize("answer", ["raises", "garbage", "no-model"])
def test_broken_or_empty_answer_runs_on_main_model(tmp_path, monkeypatch, answer):
    with FakeLLMServer([Text("main")]) as main, FakeLLMServer([]) as routed:
        monkeypatch.setenv("HERMES_HOME", str(_home(tmp_path, main.base_url, routed.base_url)))

        def decide(**_):
            if answer == "raises":
                raise RuntimeError("plugin bug")
            return "not a dict" if answer == "garbage" else {"provider": "custom"}

        _install(monkeypatch, decide)
        result = _agent(main.base_url).run_conversation("hello")
        assert result["model"] == "fake-model"
        assert routed.main_requests() == []


@pytest.mark.parametrize("bad", [
    {"model": 123}, {"model": "   "}, {"model": ["routed-model"]}, {"provider": 7}, {"base_url": ["x"]},
    {"api_key": 5}, {"reasoning_effort": 3},
])
def test_route_with_a_malformed_field_is_skipped(monkeypatch, bad):
    """One malformed field voids that answer (nothing is stringified); a later valid answer still wins."""
    from types import SimpleNamespace
    from agent.voice_turn_route import _plugin_route
    good = {"model": "good-model"}
    answers = [{"provider": "custom", "model": "routed-model", **bad}]
    monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda _name: True)
    monkeypatch.setattr("hermes_cli.plugins.invoke_hook", lambda _name, **_: answers)
    agent = SimpleNamespace(session_id="s", platform="cli", provider="p", model="m")
    messages = [{"role": "user", "content": "hi"}]
    assert _plugin_route(agent, messages) is None
    answers.append(good)
    assert _plugin_route(agent, messages) == good


def test_route_too_large_for_its_window_runs_on_main_model(tmp_path, monkeypatch):
    with FakeLLMServer([Text("main")]) as main, FakeLLMServer([]) as routed:
        monkeypatch.setenv("HERMES_HOME", str(_home(tmp_path, main.base_url, routed.base_url, context=1000)))
        _install(monkeypatch, lambda **_: _route(routed.base_url))
        result = _agent(main.base_url).run_conversation("x " * 4000)
        assert result["model"] == "fake-model"
        assert routed.main_requests() == []


def test_delegated_child_is_not_routed(tmp_path, monkeypatch):
    """A real ``delegate_task`` child keeps its own model and is never offered to the plugin."""
    from agent.subagents.spawn import delegate_task
    from persistence_assembly import open_persistence, profile_scope
    with FakeLLMServer([Text("child done")]) as main, FakeLLMServer([Text("routed")]) as routed:
        home = _home(tmp_path, main.base_url, routed.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        calls = _install(monkeypatch, lambda **_: _route(routed.base_url))
        db = open_persistence(profile_scope(home=home))
        parent = _agent(main.base_url, "file", session_db=db, persistence=db, session_id="parent", platform="cli")
        parent._ensure_db_session()
        delegate_task(goal="count the files", parent_agent=parent)
        parent.close()
        assert calls == [] and routed.main_requests() == []
        assert [r["model"] for r in main.main_requests()] == ["fake-model"]


def test_scheduled_job_keeps_its_pinned_model(tmp_path, monkeypatch):
    """A real cron run of a job with its own model is never offered to the plugin."""
    from tests.cron.conftest import owner_execution_runner
    with FakeLLMServer([Text("job done")]) as main, FakeLLMServer([Text("routed")]) as routed:
        home = _home(tmp_path, main.base_url, routed.base_url)
        log = _install_directory_plugin(home, monkeypatch, _route(routed.base_url))
        job = {"id": "pinned", "name": "pinned", "prompt": "route me", "model": "pinned-model", "deliver": "local",
               "schedule": {"kind": "interval", "minutes": 60}}
        success, _output, response, error = owner_execution_runner()(job)
        assert success, error
        assert response == "job done"
        assert [r["model"] for r in main.main_requests()] == ["pinned-model"]
        assert routed.main_requests() == [] and not log.exists()


def test_kanban_worker_keeps_its_card_model(tmp_path, monkeypatch):
    """A dispatcher-owned worker (``platform="cli"``) runs its card's model, not the plugin's pick."""
    with FakeLLMServer([Text("card done")]) as main, FakeLLMServer([Text("routed")]) as routed:
        home = _home(tmp_path, main.base_url, routed.base_url)
        log = _install_directory_plugin(home, monkeypatch, _route(routed.base_url))
        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_card")
        monkeypatch.setenv("HERMES_KANBAN_STOP_NUDGE", "0")
        result = _agent(main.base_url, platform="cli").run_conversation("route me")
        assert result["model"] == "fake-model"
        assert routed.main_requests() == [] and not log.exists()


@pytest.mark.parametrize("origin", ["background_review", "side_question"])
def test_internal_forks_are_not_routed(tmp_path, monkeypatch, origin):
    """A review or ``/btw`` fork replays the parent's cached prefix, so it stays on the parent's model."""
    from agent.background_review import build_cache_parity_fork
    with FakeLLMServer([Text("main"), Text("fork")]) as main, FakeLLMServer([Text("routed")]) as routed:
        monkeypatch.setenv("HERMES_HOME", str(_home(tmp_path, main.base_url, routed.base_url)))
        calls = _install(monkeypatch, lambda user_message, **_: _route(routed.base_url) if "fork" in user_message else None)
        parent = _agent(main.base_url)
        parent.run_conversation("hello")
        fork, _rt, _routed = build_cache_parity_fork(parent, {}, max_iterations=1, write_origin=origin)
        assert fork.run_conversation("fork work")["model"] == "fake-model"
        assert [c["user_message"] for c in calls] == ["hello"] and routed.main_requests() == []


def test_unavailable_plugin_route_notice_does_not_blame_voice_chat(tmp_path, monkeypatch):
    with FakeLLMServer([Text("main")]) as main:
        monkeypatch.setenv("HERMES_HOME", str(_home(tmp_path, main.base_url, main.base_url)))
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        _install(monkeypatch, lambda **_: {"provider": "openrouter", "model": "x/y"})
        agent = _agent(main.base_url)
        notices: list[str] = []
        monkeypatch.setattr(agent, "_emit_warning", notices.append)
        assert agent.run_conversation("hello")["model"] == "fake-model"
        notice = next(n for n in notices if "x/y" in n)
        assert "plugin" in notice.lower() and "voice" not in notice.lower()


def test_a_plugin_route_notice_does_not_silence_the_voice_one():
    """Each kind of route warns once per agent; one failing must not hide the other."""
    from types import SimpleNamespace
    from agent.voice_turn_route import PLUGIN_TASK, TASK, _warn_once
    notices: list[str] = []
    agent = SimpleNamespace(provider="p", model="m", _emit_warning=notices.append)
    target = {"provider": "q", "model": "n"}
    for task in (PLUGIN_TASK, PLUGIN_TASK, TASK, TASK):
        _warn_once(agent, target, "provider not configured", task)
    assert len(notices) == 2 and "Voice chat model" in notices[1]


def test_live_voice_delegation_keeps_the_session_model(tmp_path, monkeypatch):
    """A reasoning-only voice turn runs on the session's own model; the next typed turn is routed again."""
    with FakeLLMServer([Text("main")]) as main, FakeLLMServer([Text("routed")]) as routed:
        monkeypatch.setenv("HERMES_HOME", str(_home(tmp_path, main.base_url, routed.base_url)))
        calls = _install(monkeypatch, lambda **_: _route(routed.base_url))
        agent = _agent(main.base_url)
        agent._voice_reasoning_only_pending = True
        first = agent.run_conversation("delegated by live voice")
        assert first["model"] == "fake-model"
        assert calls == [] and routed.main_requests() == []
        assert agent.run_conversation("typed", conversation_history=first["messages"])["model"] == "routed-model"


@pytest.mark.parametrize("content,text,attached", [
    ("plain words", "plain words", False),
    ([{"type": "text", "text": "@tag look at this"}, {"type": "image_url", "image_url": {"url": "data:x"}}],
     "@tag look at this", True),
    ([{"type": "input_text", "text": "a"}, {"type": "input_text", "text": "b"}], "a\nb", False),
    ([{"type": "image_url", "image_url": {"url": "data:x"}}], "", True),
])
def test_hook_gets_the_text_of_a_message_with_attachments(monkeypatch, content, text, attached):
    """A message with an image still reaches the router with its words (and any routing tag)."""
    from types import SimpleNamespace
    from agent.voice_turn_route import _plugin_route
    calls = _install(monkeypatch, lambda **_: None)
    agent = SimpleNamespace(session_id="s", platform="desktop", provider="p", model="m")
    _plugin_route(agent, [{"role": "user", "content": content}])
    assert (calls[0]["user_message"], calls[0]["has_attachments"]) == (text, attached)
