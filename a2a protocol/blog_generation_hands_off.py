#!/usr/bin/env python
# coding: utf-8

# In[34]:


import logging
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, MessagesState, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file


# In[35]:


#gpt-6-luna
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("hybrid-langgraph")


# In[36]:


class ResearcherDecision(BaseModel):
    next_node: Literal["writer", "supervisor"] = Field(
        description="Use 'writer' if enough facts are gathered; use 'supervisor' if scope is unclear or needs review."
    )
    research_notes: str = Field(description="Concise research notes and key trade-offs.")
    reason: str = Field(description="Short explanation for the routing choice.")


class WriterDecision(BaseModel):
    next_node: Literal["finish", "supervisor"] = Field(
        description="Use 'finish' when the draft is complete; use 'supervisor' only if major gaps or revisions are needed."
    )
    draft: str = Field(description="Current draft combining the topic and research notes.")
    reason: str = Field(description="Short explanation for finishing or requesting supervisor review.")


class SupervisorDecision(BaseModel):
    next_node: Literal["researcher", "writer", "finish"] = Field(
        description="Choose 'researcher' for more facts, 'writer' to draft/revise, or 'finish' to end."
    )
    guidance: str = Field(description="Clear instruction or feedback for the next step.")


class HybridState(MessagesState):
    topic: str = ""
    research_notes: str = ""
    draft: str = ""
    revision_count: int = 0
    max_revisions: int = 2
    step_count: int = 0
    max_steps: int = 5


# In[37]:


def get_llm() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-6-luna", timeout=60.0, max_retries=2)

def _loop_limit_reached(state: HybridState) -> bool:
    revisions = state.get("revision_count", 0)
    max_revisions = state.get("max_revisions", 2)
    steps = state.get("step_count", 0)
    max_steps = state.get("max_steps", 5)
    return revisions >= max_revisions or steps >= max_steps

def supervisor_node(
    state: HybridState,
) -> Command[Literal["researcher", "writer", "__end__"]]:
    """Coordinates scope, reviews escalations, and enforces loop caps."""
    steps = state.get("step_count", 0) + 1
    topic = state.get("topic") or (
        state["messages"][-1].content if state.get("messages") else ""
    )
    revisions = state.get("revision_count", 0)
    max_revisions = state.get("max_revisions", 2)
    max_steps = state.get("max_steps", 5)

    if steps > max_steps or revisions > max_revisions:
        logger.warning(
            "Loop guard triggered in supervisor (steps=%s/%s, revisions=%s/%s) -> END",
            steps,
            max_steps,
            revisions,
            max_revisions,
        )
        return Command(
            update={"topic": topic, "step_count": steps},
            goto=END,
        )

    router_llm = get_llm().with_structured_output(SupervisorDecision)
    system_msg = SystemMessage(
        content=(
            "You are the supervisor of a hybrid research-and-writing workflow.\n"
            f"Topic: {topic}\n"
            f"Has research notes: {bool(state.get('research_notes'))}\n"
            f"Has draft: {bool(state.get('draft'))}\n"
            f"Revisions used: {revisions}/{max_revisions}, Step: {steps}/{max_steps}\n\n"
            "Rules:\n"
            "- If no research_notes exist yet, route to 'researcher'.\n"
            "- If research_notes exist and no draft exists yet, route to 'writer'.\n"
            "- If revisions >= max_revisions, route to 'writer' (to finalize) or 'finish'.\n"
            "- Otherwise route to 'researcher' for missing facts or 'writer' for targeted revisions."
        )
    )

    try:
        decision: SupervisorDecision = router_llm.invoke([system_msg] + state["messages"])
        logger.info("Supervisor -> %s (%s)", decision.next_node, decision.guidance)

        target_map = {
            "researcher": "researcher",
            "writer": "writer",
            "finish": END,
        }
        target = target_map[decision.next_node]

        # Prevent ending before a draft exists unless step/revision guard hit
        if target is END and not state.get("draft"):
            target = "researcher" if not state.get("research_notes") else "writer"

        return Command(
            update={
                "topic": topic,
                "step_count": steps,
                "messages": [
                    AIMessage(
                        content=f"[Supervisor -> {decision.next_node}]: {decision.guidance}",
                        name="supervisor",
                    )
                ],
            },
            goto=target,
        )
    except Exception as exc:
        logger.exception("Supervisor routing failed (%s); falling back deterministically.", exc)
        fallback = "researcher" if not state.get("research_notes") else "writer"
        return Command(
            update={"topic": topic, "step_count": steps},
            goto=fallback,
        )


def researcher_node(
    state: HybridState,
) -> Command[Literal["writer", "supervisor"]]:
    """Researches the topic and decides whether to jump straight to writer or escalate to supervisor."""
    steps = state.get("step_count", 0) + 1
    topic = state.get("topic") or (
        state["messages"][-1].content if state.get("messages") else ""
    )

    research_llm = get_llm().with_structured_output(ResearcherDecision)
    system_msg = SystemMessage(
        content=(
            "You are a technical researcher.\n"
            f"Topic: {topic}\n"
            f"Existing research notes:\n{state.get('research_notes') or 'None'}\n"
            f"Existing draft:\n{state.get('draft') or 'None'}\n\n"
            "Gather accurate, concise facts and trade-offs.\n"
            "Choose next_node='writer' when you have solid facts for drafting.\n"
            "Choose next_node='supervisor' only if the topic scope is ambiguous or requires supervisor direction."
        )
    )

    try:
        decision: ResearcherDecision = research_llm.invoke([system_msg] + state["messages"])
        logger.info("Researcher -> %s (%s)", decision.next_node, decision.reason)
        return Command(
            update={
                "topic": topic,
                "research_notes": decision.research_notes,
                "step_count": steps,
                "messages": [
                    AIMessage(
                        content=f"[Researcher -> {decision.next_node}]\n{decision.research_notes}",
                        name="researcher",
                    )
                ],
            },
            goto=decision.next_node,
        )
    except Exception as exc:
        logger.exception("Researcher failed (%s); escalating to supervisor.", exc)
        return Command(
            update={
                "topic": topic,
                "step_count": steps,
                "messages": [
                    AIMessage(
                        content=f"[Researcher error -> supervisor]: {exc}",
                        name="researcher",
                    )
                ],
            },
            goto="supervisor",
        )


def writer_node(
    state: HybridState,
) -> Command[Literal["supervisor", "__end__"]]:
    """Drafts from topic + research_notes and decides whether to finish or go to supervisor for revision."""
    steps = state.get("step_count", 0) + 1
    topic = state.get("topic") or ""
    notes = state.get("research_notes") or ""
    revisions = state.get("revision_count", 0)
    max_revisions = state.get("max_revisions", 2)

    writer_llm = get_llm().with_structured_output(WriterDecision)
    force_finish = _loop_limit_reached(state)

    system_msg = SystemMessage(
        content=(
            "You are a technical writer.\n"
            f"Topic: {topic}\n"
            f"Research Notes:\n{notes}\n"
            f"Previous Draft:\n{state.get('draft') or 'None'}\n"
            f"Revisions used: {revisions}/{max_revisions}, Force finish: {force_finish}\n\n"
            "Combine the topic and research notes into a clear, structured draft.\n"
            "If Force finish is True or the draft covers the topic well, set next_node='finish'.\n"
            "Only set next_node='supervisor' if major facts are missing or a supervisor review/revision is needed."
        )
    )

    try:
        decision: WriterDecision = writer_llm.invoke([system_msg] + state["messages"])

        if force_finish or decision.next_node == "finish":
            logger.info("Writer -> END (%s)", decision.reason)
            return Command(
                update={
                    "draft": decision.draft,
                    "step_count": steps,
                    "messages": [
                        AIMessage(content=decision.draft, name="writer"),
                    ],
                },
                goto=END,
            )

        new_revisions = revisions + 1
        logger.info(
            "Writer -> supervisor for revision %s/%s (%s)",
            new_revisions,
            max_revisions,
            decision.reason,
        )
        return Command(
            update={
                "draft": decision.draft,
                "revision_count": new_revisions,
                "step_count": steps,
                "messages": [
                    AIMessage(
                        content=f"[Writer Draft -> supervisor]\n{decision.draft}",
                        name="writer",
                    )
                ],
            },
            goto="supervisor",
        )
    except Exception as exc:
        logger.exception("Writer failed (%s); ending safely.", exc)
        fallback_draft = state.get("draft") or notes or "Unable to complete draft due to a model error."
        return Command(
            update={
                "draft": fallback_draft,
                "step_count": steps,
                "messages": [AIMessage(content=fallback_draft, name="writer")],
            },
            goto=END,
        )


# In[38]:

def run_graph() -> CompiledStateGraph:
    builder = StateGraph(HybridState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("writer", writer_node)

        # Initial entry goes through supervisor; subsequent transitions come from Command.goto
    builder.add_edge(START, "supervisor")

    graph = builder.compile()

    return graph
