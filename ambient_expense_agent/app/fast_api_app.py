import base64
import json
import logging
import os
import uuid

import google.auth
from fastapi import FastAPI, Request, BackgroundTasks
from google.adk.cli.fast_api import get_fast_api_app
from google.genai import types

from expense_agent.agent import root_agent
from google.adk.apps import App
from google.adk.runners import InMemoryRunner

# Standard Python logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Try to get GCP credentials, but don't crash if they are missing
try:
    _, project_id = google.auth.default()
except Exception:
    pass

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Initialize the ADK FastAPI App with otel_to_cloud=False
app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=True,
    session_service_uri=None,
    otel_to_cloud=False,
)
app.title = "ambient-expense-agent"
app.description = "Ambient Expense Approval Webhook"

import httpx

def normalize_subscription(sub_path: str) -> str:
    """Normalize fully-qualified Pub/Sub subscription to a short name."""
    if "/" in sub_path:
        return sub_path.split("/")[-1]
    return sub_path

async def process_pubsub_message(data: dict, session_id: str):
    """Hits the local ADK webhook to run the workflow in the background."""
    logger.info(f"Starting background workflow for session: {session_id}")
    try:
        async with httpx.AsyncClient() as client:
            # 1. Create session (ADK generates the ID)
            session_resp = await client.post(
                "http://127.0.0.1:8080/apps/expense_agent/users/pubsub-service/sessions",
                json={},
                timeout=10.0
            )
            created_session_id = session_resp.json().get("id")
            
            # 2. Trigger workflow with the valid session ID
            payload = {
                "appName": "expense_agent",
                "userId": "pubsub-service",
                "sessionId": created_session_id,
                "newMessage": {
                    "role": "user",
                    "parts": [{"text": json.dumps({"data": data})}]
                }
            }
            resp = await client.post(
                "http://127.0.0.1:8080/run",
                json=payload,
                timeout=60.0
            )
            if resp.status_code == 200:
                logger.info(f"[{created_session_id}] Workflow executed successfully. (Triggered by {session_id})")
            else:
                logger.error(f"[{created_session_id}] Workflow failed: {resp.text}")
    except Exception as e:
        logger.error(f"[{session_id}] Workflow execution error: {e}")


@app.post("/")
async def pubsub_push(request: Request, background_tasks: BackgroundTasks):
    """Webhook endpoint for Pub/Sub push messages."""
    envelope = await request.json()
    if "message" not in envelope:
        return {"status": "error", "message": "Invalid Pub/Sub format"}
        
    message = envelope["message"]
    
    # 1. Normalize the subscription name
    sub_name = normalize_subscription(envelope.get("subscription", "unknown-sub"))
    
    # 2. Derive a readable session ID from the sub name and message ID
    msg_id = message.get("messageId", str(uuid.uuid4()))
    session_id = f"{sub_name}-{msg_id}"
    
    # 3. Decode the base64 data
    data = {}
    if "data" in message:
        decoded = base64.b64decode(message["data"]).decode("utf-8")
        try:
            data = json.loads(decoded)
        except json.JSONDecodeError:
            data = decoded
            
    # 4. Schedule the workflow run in the background (so we ACK Pub/Sub immediately)
    background_tasks.add_task(process_pubsub_message, data, session_id)
    
    # 5. Return HTTP 200 to ACK the message
    return {"status": "success", "session_id": session_id}


if __name__ == "__main__":
    import uvicorn
    # Serving on port 8080 as requested
    uvicorn.run(app, host="0.0.0.0", port=8080)
