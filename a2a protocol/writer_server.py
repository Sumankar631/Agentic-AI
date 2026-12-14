import uvicorn
from starlette.applications import Starlette
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from a2a.helpers import new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import LegacyRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from blog_generation_hands_off import run_graph
from a2a.server.tasks.task_updater import TaskUpdater
from a2a.types.a2a_pb2 import Part

from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Role,
)
from a2a.helpers import new_task
from a2a.types import TaskState

load_dotenv()


class WriterAgentExecutor(AgentExecutor):
    """Remote Writer agent that turns research notes or prompts into a clean draft."""

    def __init__(self):
        self.agent = run_graph()

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(
            event_queue=event_queue,
            task_id=context.task_id,
            context_id=context.context_id,
        )

        await event_queue.enqueue_event(
            new_task(
                task_id=context.task_id,
                context_id=context.context_id,
                state=TaskState.TASK_STATE_SUBMITTED,
            )
        )

        await updater.start_work()

        # Extract the user's text from the incoming A2A message.
        user_input: str = context.get_user_input()

        result = await self.agent.ainvoke({
        "messages": [HumanMessage(content=user_input)]
        })

        draft = result.get("draft")
        if not isinstance(draft, str) or not draft.strip():
            raise TypeError("The writing graph returned no text draft.")

        reply = updater.new_agent_message(parts=[Part(text=draft)])
        await updater.complete(reply)


    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        # Required abstract method; implement task cancellation if managing long-running tasks
        return None


def build_writer_card(url: str = "http://127.0.0.1:9999/") -> AgentCard:
    skill = AgentSkill(
        id="draft_article",
        name="Technical Writer",
        description="Drafts structured explanations from notes or prompts.",
        tags=["writing", "drafting"],
        examples=["Write a concise summary of medallion architecture."],
    )
    return AgentCard(
        name="Remote Writer Agent",
        description="A2A remote agent that drafts clear technical responses.",
        version="1.0.0",
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        capabilities=AgentCapabilities(streaming=False, push_notifications=False),
        skills=[skill],
        supported_interfaces=[
            AgentInterface(
                protocol_binding="JSONRPC",
                protocol_version="1.0",
                url=url,
            )
        ],
    )


agent_card = build_writer_card()
request_handler = LegacyRequestHandler(
    agent_executor=WriterAgentExecutor(),
    task_store=InMemoryTaskStore(),
    agent_card=agent_card,
)

app = Starlette(
    routes=[
        *create_agent_card_routes(agent_card),
        *create_jsonrpc_routes(request_handler, "/"),
    ]
)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=9999)