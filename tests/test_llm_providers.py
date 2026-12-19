"""LLM provider configuration (OpenAI and Groq). Fully offline: the OpenAI SDK client is mocked or
only constructed, and no request is ever sent."""

import httpx
import openai
import pytest

from qtap import settings as settings_module
from qtap.ai import llm, orchestrator
from qtap.ai.llm import LLMNotConfigured
from qtap.settings import GROQ_BASE_URL, GROQ_MODEL, Settings, load_settings

FAKE_GROQ_KEY = "gsk_" + "fakeTestKey0" * 4    # not a real credential
FAKE_OPENAI_KEY = "sk-" + "fakeTestKey0" * 4


def groq(**kw) -> Settings:
    return Settings(_env_file=None, llm_provider="groq", groq_api_key=FAKE_GROQ_KEY, **kw)


class RecordingOpenAI:
    """Stands in for openai.OpenAI and records the constructor arguments."""
    calls: list = []

    def __init__(self, **kwargs):
        RecordingOpenAI.calls.append(kwargs)


@pytest.fixture(autouse=True)
def no_local_env_file(monkeypatch):
    """load_settings() reads .env; a developer's own provider settings must not change these tests."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)


@pytest.fixture
def recorder(monkeypatch):
    RecordingOpenAI.calls = []
    monkeypatch.setattr(openai, "OpenAI", RecordingOpenAI)
    return RecordingOpenAI


# ------------------------------------------------------------------ client configuration
def test_groq_client_uses_the_openai_sdk_with_groq_endpoint_key_and_timeout(recorder):
    llm.build_client(groq(groq_timeout_seconds=30))
    assert recorder.calls == [{"api_key": FAKE_GROQ_KEY, "base_url": GROQ_BASE_URL, "timeout": 30}]


def test_groq_defaults():
    s = groq()
    assert (s.provider, s.provider_label, s.llm_model, s.llm_base_url) == ("groq", "Groq", GROQ_MODEL, GROQ_BASE_URL)
    assert GROQ_MODEL == "openai/gpt-oss-120b" and GROQ_BASE_URL == "https://api.groq.com/openai/v1"
    assert s.llm_configured and s.llm_status == "Groq · openai/gpt-oss-120b"


def test_real_sdk_client_points_at_groq_without_any_request():
    client = llm.build_client(groq())  # constructing the client sends nothing
    assert str(client.base_url).rstrip("/") == GROQ_BASE_URL
    assert client.api_key == FAKE_GROQ_KEY


def test_provider_name_and_model_are_case_and_space_tolerant():
    s = Settings(_env_file=None, llm_provider="  GROQ ", groq_api_key=FAKE_GROQ_KEY, groq_model="llama-3.3-70b")
    assert s.provider == "groq" and s.llm_model == "llama-3.3-70b"


# ------------------------------------------------------------------ legacy OpenAI behaviour
def test_openai_remains_the_default_provider(recorder):
    s = Settings(_env_file=None, openai_api_key=FAKE_OPENAI_KEY)
    assert s.provider == "openai" and s.llm_model == "gpt-4o-mini" and s.llm_base_url is None
    llm.build_client(s)
    assert recorder.calls == [{"api_key": FAKE_OPENAI_KEY, "timeout": 60.0}]  # no base_url, as before


def test_empty_provider_falls_back_to_openai():
    s = Settings(_env_file=None, llm_provider="", openai_api_key=FAKE_OPENAI_KEY, openai_model="gpt-4.1-mini")
    assert s.provider == "openai" and s.llm_model == "gpt-4.1-mini" and s.llm_configured


def test_groq_key_alone_does_not_switch_provider():
    """Selecting Groq is explicit (LLM_PROVIDER=groq); an OpenAI deployment is never silently rerouted."""
    s = Settings(_env_file=None, groq_api_key=FAKE_GROQ_KEY)
    assert s.provider == "openai" and not s.llm_configured and "OPENAI_API_KEY" in s.llm_status


# ------------------------------------------------------------------ missing / invalid credentials
@pytest.mark.parametrize("key", [None, "", "   "])
def test_missing_groq_key_disables_the_assistant(key):
    s = Settings(_env_file=None, llm_provider="groq", groq_api_key=key)
    assert not s.llm_configured and "GROQ_API_KEY" in s.llm_status
    with pytest.raises(LLMNotConfigured, match="GROQ_API_KEY"):
        llm.build_client(s)


@pytest.mark.parametrize("key", ["<your-groq-api-key>", "gsk_short", "gsk_abc def0123456789012345",
                                 '"gsk_0123456789012345678901"', "replace_me_with_the_real_groq_key",
                                 "your-groq-key-goes-here-1234567890"])
def test_invalid_groq_key_is_rejected_without_echoing_it(key, recorder):
    s = Settings(_env_file=None, llm_provider="groq", groq_api_key=key)
    assert not s.llm_configured and "does not look like a valid API key" in s.llm_status
    assert key.strip('"') not in s.llm_status
    with pytest.raises(LLMNotConfigured) as exc:
        llm.build_client(s)
    assert key not in str(exc.value) and recorder.calls == []


def test_unsupported_provider_is_reported_not_crashing():
    s = Settings(_env_file=None, llm_provider="anthropic", openai_api_key=FAKE_OPENAI_KEY)
    assert not s.llm_configured and "not supported" in s.llm_status and "groq" in s.llm_status


def test_non_https_groq_base_url_is_refused():
    s = groq(groq_base_url="http://api.groq.com/openai/v1")
    assert not s.llm_configured and "https" in s.llm_status


def test_ask_without_provider_raises_not_configured(monkeypatch):
    monkeypatch.setattr(orchestrator, "get_settings", lambda: Settings(_env_file=None, llm_provider="groq"))
    monkeypatch.setattr(llm, "get_settings", lambda: Settings(_env_file=None, llm_provider="groq"))
    with pytest.raises(LLMNotConfigured, match="GROQ_API_KEY"):
        orchestrator.ask("What is the Sharpe ratio of TCS?")


# ------------------------------------------------------------------ secrecy
def test_key_never_appears_in_repr_status_or_dump():
    s = groq()
    for text in (repr(s), str(s), s.llm_status, str(s.model_dump()), s.model_dump_json()):
        assert FAKE_GROQ_KEY not in text


@pytest.mark.parametrize("status, cls, expected", [
    (401, openai.AuthenticationError, "The configured Groq API key was rejected. Check GROQ_API_KEY."),
    (403, openai.PermissionDeniedError, "not allowed to use model openai/gpt-oss-120b"),
    (404, openai.NotFoundError, "Groq does not offer model openai/gpt-oss-120b"),
    (429, openai.RateLimitError, "Groq account is rate limited"),
    (500, openai.InternalServerError, "Groq returned an error (HTTP 500)"),
])
def test_provider_errors_are_described_safely(status, cls, expected):
    response = httpx.Response(status, request=httpx.Request("POST", GROQ_BASE_URL + "/chat/completions"))
    exc = cls(f"raw provider message mentioning {FAKE_GROQ_KEY}", response=response, body=None)
    message = llm.describe_error(exc, groq())
    assert expected in message and FAKE_GROQ_KEY not in message


def test_openai_error_messages_are_unchanged():
    response = httpx.Response(401, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))
    exc = openai.AuthenticationError("bad key", response=response, body=None)
    assert llm.describe_error(exc, Settings(_env_file=None, openai_api_key=FAKE_OPENAI_KEY)) == (
        "The configured OpenAI API key was rejected. Check OPENAI_API_KEY.")


# ------------------------------------------------------------------ model used everywhere
def test_assistant_uses_the_groq_model_for_tool_calls_answer_trace_and_run_record(monkeypatch, fake_llm):
    monkeypatch.setattr(orchestrator, "get_settings", groq)
    client = fake_llm([[("get_risk_metrics", {"instrument": "TCS.NS"})], "Answer without figures."])
    r = orchestrator.ask("What is the drawdown of TCS?", client=client)
    assert [q["model"] for q in client.requests] == [GROQ_MODEL, GROQ_MODEL]
    assert client.requests[0]["tools"] and client.requests[0]["tool_choice"] == "auto"  # tool calling kept
    assert r["provider"] == "groq" and r["model"] == GROQ_MODEL
    assert any(s["summary"] == f"model: Groq {GROQ_MODEL}" for s in r["trace"]["steps"])
    assert orchestrator.get_run(r["run_id"])["model"] == GROQ_MODEL


def test_tool_allowlist_still_applies_with_groq(monkeypatch, fake_llm):
    monkeypatch.setattr(orchestrator, "get_settings", groq)
    client = fake_llm([[("write_research_report", {"instrument": "TCS.NS"})], "Done."])
    r = orchestrator.ask("What is the Sharpe ratio of TCS?", client=client, agent_keys=["risk"])
    offered = {t["function"]["name"] for t in client.requests[0]["tools"]}
    assert "write_research_report" not in offered
    assert r["tools_used"] == []  # a tool outside the routed agents is refused, not executed


def test_report_narrative_uses_the_groq_model_and_keeps_grounding(monkeypatch, fake_llm):
    monkeypatch.setattr(orchestrator, "get_settings", groq)
    trace = orchestrator.ExecutionTrace(mode="workflow", request="t")
    client = fake_llm(["The Sharpe ratio was 1.23 and CAGR was 9.99."])
    story = orchestrator._narrative({"risk": {"Sharpe": 1.23}}, trace, client)
    assert client.requests[0]["model"] == GROQ_MODEL
    assert story["model"] == GROQ_MODEL and story["provider"] == "groq"
    assert story["grounding"]["ungrounded_numbers"] == ["9.99"]  # grounding check unchanged
    assert trace.steps[-1].summary.startswith(f"Groq {GROQ_MODEL}:")


def test_health_reports_the_active_provider_and_model(monkeypatch):
    from fastapi.testclient import TestClient

    from qtap.api import main

    monkeypatch.setattr(main, "get_settings", groq)
    body = TestClient(main.app).get("/health").json()
    assert body["llm_configured"] is True and body["llm_provider"] == "groq" and body["model"] == GROQ_MODEL
    assert FAKE_GROQ_KEY not in str(body)


def test_groq_never_requests_openai_embeddings(monkeypatch):
    from qtap.ai import rag

    monkeypatch.setattr(settings_module, "get_settings", lambda: groq(rag_embeddings="openai"))
    monkeypatch.setattr(llm, "build_client", lambda *a, **k: pytest.fail("no embeddings client for Groq"))
    kb = rag.get_knowledge_base(rebuild=True)
    assert type(kb.embedder).__name__ != "OpenAIEmbedder"
    rag.get_knowledge_base(rebuild=True)


# ------------------------------------------------------------------ Streamlit secrets and public deployments
def test_streamlit_secrets_fill_settings_but_keep_public_ai_disabled(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER")  # conftest pins it; here the provider must come from secrets
    s = load_settings({"llm_provider": "groq", "groq_api_key": FAKE_GROQ_KEY, "groq_model": "openai/gpt-oss-20b"})
    assert s.provider == "groq" and s.llm_model == "openai/gpt-oss-20b" and s.llm_config_error is None
    assert s.ai_public_access_blocked and not s.llm_configured
    assert "disabled on this public deployment" in s.llm_status and FAKE_GROQ_KEY not in s.llm_status
    with pytest.raises(LLMNotConfigured, match="public deployment"):
        llm.build_client(s)


def test_environment_wins_over_streamlit_secrets(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER")
    monkeypatch.setenv("GROQ_MODEL", "from-env")
    s = load_settings({"llm_provider": "groq", "groq_model": "from-secrets"})
    assert s.llm_model == "from-env" and s.provider == "groq"


def test_key_in_secrets_blocks_access_even_if_also_exported_to_env(monkeypatch):
    """Streamlit can export root-level secrets as env vars; the key is still a hosted one."""
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", FAKE_GROQ_KEY)
    s = load_settings({"llm_provider": "groq", "groq_api_key": FAKE_GROQ_KEY})
    assert not s.llm_configured and s.ai_public_access_blocked


def test_local_env_key_without_secrets_enables_the_assistant(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", FAKE_GROQ_KEY)
    s = load_settings({})
    assert s.llm_configured and s.llm_model == GROQ_MODEL


def test_public_deployment_flag_disables_ai(monkeypatch):
    monkeypatch.setenv("PUBLIC_DEPLOYMENT", "true")
    s = load_settings({})
    s2 = Settings(_env_file=None, llm_provider="groq", groq_api_key=FAKE_GROQ_KEY)
    assert not s2.llm_configured and s2.ai_public_access_blocked and s.public_deployment


def test_hosted_flag_cannot_be_cleared_from_the_environment(monkeypatch):
    monkeypatch.setenv("_HOSTED_CREDENTIALS", "false")
    monkeypatch.setenv("HOSTED_CREDENTIALS", "false")
    assert load_settings({"groq_api_key": FAKE_GROQ_KEY}).ai_public_access_blocked


class FakeSecrets:
    def __init__(self, data=None, exists=True, error=None):
        self.data, self.exists, self.error = data or {}, exists, error

    def load_if_toml_exists(self):
        if self.error:
            raise self.error
        return self.exists

    def to_dict(self):
        return dict(self.data)


@pytest.mark.parametrize("secrets, expected", [
    (FakeSecrets({"GROQ_API_KEY": FAKE_GROQ_KEY, "LLM_PROVIDER": "groq", "unrelated": "x",
                  "connections": {"db": {"password": "p"}}}), {"groq_api_key": FAKE_GROQ_KEY, "llm_provider": "groq"}),
    (FakeSecrets(exists=False), {}),
    (FakeSecrets(error=ValueError("broken toml")), {}),
])
def test_streamlit_secrets_are_read_explicitly_and_filtered(monkeypatch, secrets, expected):
    import streamlit

    monkeypatch.setenv("QTAP_STREAMLIT_SECRETS", "on")
    monkeypatch.setattr(streamlit, "secrets", secrets)
    assert settings_module._streamlit_secrets() == expected


def test_streamlit_secrets_can_be_switched_off(monkeypatch):
    import streamlit

    monkeypatch.setenv("QTAP_STREAMLIT_SECRETS", "off")
    monkeypatch.setattr(streamlit, "secrets", FakeSecrets({"GROQ_API_KEY": FAKE_GROQ_KEY}))
    assert settings_module._streamlit_secrets() == {}


def test_empty_env_value_does_not_hide_a_streamlit_secret(monkeypatch):
    """A blank GROQ_API_KEY= (as copied from .env.example) must not block the key in secrets."""
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    s = load_settings({"groq_api_key": FAKE_GROQ_KEY})
    assert s.llm_config_error is None and s.llm_api_key() == FAKE_GROQ_KEY
