import asyncio
import httpx
import uuid

from a2a.client import A2ACardResolver, ClientConfig, create_client
from a2a.helpers import get_artifact_text, get_message_text, new_text_message
from a2a.types import Message, Role, SendMessageRequest, StreamResponse, Task


def extract_response_text(event: object) -> str:
    """Extracts readable text from an A2A Message, Task, or wrapper response."""
    if hasattr(event, "root"):
        event = event.root

    if isinstance(event, StreamResponse):
        payload = event.WhichOneof("payload")
        if payload is None:
            return ""
        event = getattr(event, payload)

    if isinstance(event, Message):
        return get_message_text(event)

    if isinstance(event, Task):
        texts: list[str] = []
        for artifact in event.artifacts or []:
            art_text = get_artifact_text(artifact)
            if art_text:
                texts.append(art_text)
        if texts:
            return "\n".join(texts)
        if event.status and event.status.message:
            return get_message_text(event.status.message)

    return str(event)


async def main() -> None:
    base_url = "http://127.0.0.1:9999"

    async with httpx.AsyncClient(timeout=180.0) as http_client:
        client = await create_client(
            base_url,
            client_config=ClientConfig(
                streaming=False,
                httpx_client=http_client,
            ),
        )

        try:
            message_payload = new_text_message(
                "Write a concise summary of AI innovations in India under 500 words.",
                role=Role.ROLE_USER,
            )
            request = SendMessageRequest(message=message_payload)

            async for response_event in client.send_message(request):
                text = extract_response_text(response_event)
                if text:
                    print("Writer Agent Response:\n")
                    print(text)
        finally:
            await client.close()


if __name__ == "__main__":
    asyncio.run(main())