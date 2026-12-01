import os
import sqlite3
from datetime import date

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver


@pytest.fixture(scope="session", autouse=True)
def test_db(tmp_path_factory):
    """Seed a fresh deterministic DB and point the app settings at it."""
    path = str(tmp_path_factory.mktemp("data") / "shop_test.db")
    os.environ["SHOP_DB_PATH"] = path
    os.environ["GROQ_API_KEY"] = ""
    from app.config import get_settings

    get_settings.cache_clear()
    from app.db.seed import build_database

    build_database(path, seed=42, today=date.today())
    return path


@pytest.fixture
def db_conn(test_db):
    conn = sqlite3.connect(test_db)
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()


class ScriptedLLM(BaseChatModel):
    """Fake chat model that replays a script of AIMessages (agents) and Route objects (supervisor)."""

    script: list = []
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _next(self):
        assert self.script, "ScriptedLLM ran out of scripted responses"
        self.calls += 1
        return self.script.pop(0)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        item = self._next()
        assert isinstance(item, AIMessage), f"Expected AIMessage in script, got {type(item).__name__}"
        return ChatResult(generations=[ChatGeneration(message=item)])

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        def route(_):
            item = self._next()
            assert isinstance(item, schema), f"Expected {schema.__name__} in script, got {type(item).__name__}"
            return item

        return RunnableLambda(route)


@pytest.fixture
def make_service():
    from app.graph import build_graph
    from app.service import SupportService

    def _make(script):
        llm = ScriptedLLM(script=list(script))
        return SupportService(build_graph(llm, checkpointer=InMemorySaver())), llm

    return _make
