import asyncio
from typing import Any

import pytest

from livekit.agents import Agent, AgentSession, RunContext, ToolCallEnded
from livekit.agents.llm import ChatContext, FunctionToolCall, ToolFlag, function_tool

from .fake_llm import FakeLLM, FakeLLMResponse

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

_PROMISE = "will be delivered to you"


class _LookupAgent(Agent):
    def __init__(self, chat_ctx: ChatContext | None = None) -> None:
        super().__init__(instructions="You look things up.", chat_ctx=chat_ctx)
        self.started = asyncio.Event()

    @function_tool(flags=ToolFlag.CANCELLABLE)
    async def lookup(self, ctx: RunContext) -> str:
        """Look something up."""
        self.started.set()
        await asyncio.Event().wait()  # never returns on its own
        return "found it"


class _RecordingLLM(FakeLLM):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.chat_ctxs: list[ChatContext] = []

    def chat(self, *, chat_ctx: ChatContext, **kwargs: Any) -> Any:  # type: ignore[override]
        self.chat_ctxs.append(chat_ctx.copy())
        return super().chat(chat_ctx=chat_ctx, **kwargs)


def _outputs(chat_ctx: ChatContext) -> list[str]:
    return [i.output for i in chat_ctx.items if i.type == "function_call_output"]


async def _session_with_running_tool() -> tuple[AgentSession, asyncio.Task[Any], list[Any]]:
    llm = FakeLLM(
        fake_responses=[
            FakeLLMResponse(
                input="Look it up.",
                content="",
                ttft=0.1,
                duration=0.2,
                tool_calls=[FunctionToolCall(name="lookup", arguments="{}", call_id="call_1")],
            )
        ]
    )
    session = AgentSession[None](llm=llm)
    updates: list[Any] = []
    session.on("tool_execution_updated", lambda ev: updates.append(ev.update))
    agent = _LookupAgent()
    await session.start(agent, session_host=False)

    async def _run() -> Any:
        return await session.run(user_input="Look it up.")

    run = asyncio.create_task(_run())
    await asyncio.wait_for(agent.started.wait(), timeout=10)
    return session, run, updates


async def _close(session: AgentSession, run: asyncio.Task[Any]) -> None:
    await asyncio.wait_for(session.aclose(), timeout=60)
    await asyncio.gather(run, return_exceptions=True)


def _ended_status(updates: list[Any]) -> list[str]:
    return [u.status for u in updates if isinstance(u, ToolCallEnded)]


async def test_close_cancels_the_tool_but_keeps_the_promise():
    session, run, updates = await _session_with_running_tool()

    await _close(session, run)
    await asyncio.sleep(3600)

    assert _ended_status(updates) == ["cancelled"]
    outputs = _outputs(session.history)
    assert not any(_PROMISE in o for o in outputs), outputs


async def test_interrupt_then_close_keeps_the_promise():
    session, run, updates = await _session_with_running_tool()

    session.interrupt()
    await asyncio.sleep(30)  # past INTERRUPTION_TIMEOUT, so the turn releases the tool
    await _close(session, run)

    assert _ended_status(updates) == ["cancelled"]
    outputs = _outputs(session.history)
    assert not any(_PROMISE in o for o in outputs), outputs


async def test_resumed_session_sends_the_promise_to_the_model():
    session, run, _ = await _session_with_running_tool()
    await _close(session, run)

    llm = _RecordingLLM(
        fake_responses=[
            FakeLLMResponse(input="Did it work?", content="Let me check.", ttft=0.1, duration=0.2)
        ]
    )
    resumed = AgentSession[None](llm=llm)
    await resumed.start(_LookupAgent(chat_ctx=session.history.copy()), session_host=False)
    try:
        await asyncio.wait_for(resumed.run(user_input="Did it work?"), timeout=60)
    finally:
        await resumed.aclose()

    sent = _outputs(llm.chat_ctxs[0])
    assert not any(_PROMISE in o for o in sent), sent
