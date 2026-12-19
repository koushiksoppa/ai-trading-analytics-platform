import json
import os
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True, scope="session")
def isolated_app_env(tmp_path_factory):
    """Point the database and upload folders at a temp dir and disable the LLM.

    Environment variables take precedence over a developer's local ``.env``,
    so tests never use a real API key or the real application database.
    """
    root = tmp_path_factory.mktemp("app")
    os.environ.update({
        "DATABASE_URL": f"sqlite:///{(root / 'test.db').as_posix()}",
        "OPENAI_API_KEY": "",
        "GROQ_API_KEY": "",
        "LLM_PROVIDER": "openai",
        "PUBLIC_DEPLOYMENT": "false",
        "QTAP_STREAMLIT_SECRETS": "off",  # a developer's .streamlit/secrets.toml must not reach tests
        "DALALOS_API_KEY": "",  # a real key in .env must never reach tests (they use httpx.MockTransport)
        "DALALOS_CACHE_DIR": str(root / "dalalos_cache"),
        "UPLOAD_DIR": str(root / "uploads"),
        "KNOWLEDGE_UPLOAD_DIR": str(root / "knowledge"),
        "RAG_EMBEDDINGS": "local",
    })
    from qtap.db import get_engine
    from qtap.settings import get_settings
    get_settings.cache_clear()
    get_engine.cache_clear()
    yield root


class FakeLLM:
    """Scripted stand-in for the OpenAI client (``client.chat.completions.create``).

    ``script`` is a list of steps; each is either a string (final answer) or a
    list of ``(tool_name, arguments_dict)`` tool calls. Every request is recorded.
    """

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        step = self.script.pop(0) if self.script else "done"
        if isinstance(step, str):
            msg = SimpleNamespace(content=step, tool_calls=None)
        else:
            calls = [SimpleNamespace(id=f"call_{i}", type="function",
                                     function=SimpleNamespace(name=n, arguments=json.dumps(a)))
                     for i, (n, a) in enumerate(step)]
            msg = SimpleNamespace(content=None, tool_calls=calls)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


@pytest.fixture
def fake_llm():
    return FakeLLM


def make_ohlcv_csv(n=300, seed=0, start="2021-01-01") -> str:
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n)))
    df = pd.DataFrame({"date": idx.strftime("%Y-%m-%d"), "open": close, "high": close * 1.01,
                       "low": close * 0.99, "close": close, "volume": rng.integers(1000, 5000, n)})
    return df.to_csv(index=False)


@pytest.fixture
def ohlcv_csv():
    return make_ohlcv_csv
