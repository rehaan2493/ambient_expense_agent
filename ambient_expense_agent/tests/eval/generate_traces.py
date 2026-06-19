import asyncio
import json
import os
import uuid
from dotenv import load_dotenv

load_dotenv()

from google.genai import types
from google.adk.apps import App
from google.adk.runners import InMemoryRunner
from expense_agent.agent import root_agent

DATASET_PATH = "tests/eval/datasets/basic-dataset.json"
TRACE_OUTPUT = "artifacts/traces/generated_traces.json"

async def main():
    os.makedirs(os.path.dirname(TRACE_OUTPUT), exist_ok=True)
    
    with open(DATASET_PATH, "r") as f:
        dataset = json.load(f)
        
    adk_app = App(name="expense_agent", root_agent=root_agent)
    runner = InMemoryRunner(app=adk_app)
    
    traces_output = {"eval_cases": []}
    
    for case in dataset.get("eval_cases", []):
        case_id = case["eval_case_id"]
        prompt = case["prompt"]
        print(f"Generating trace for {case_id}...")
        
        session_id = f"eval-{case_id}-{uuid.uuid4().hex[:8]}"
        
        parts = []
        for part in prompt.get("parts", []):
            parts.append(types.Part.from_text(text=part.get("text", "")))
        content = types.Content(role=prompt.get("role", "user"), parts=parts)
        
        turn_events = []
        turn_events.append({"author": "user", "content": prompt})
        
        is_paused = False
        invocation_id = None
        
        # 0. Ensure session exists in the runner's session service
        await runner.session_service.create_session(
            app_name="expense_agent",
            user_id="eval-user",
            session_id=session_id
        )
        
        # 1. Run initial request
        try:
            async for event in runner.run_async(
                user_id="eval-user",
                session_id=session_id,
                new_message=content
            ):
                if hasattr(event, "content") and getattr(event, "content"):
                    turn_events.append({
                        "author": "expense_agent",
                        "content": event.content.model_dump(exclude_none=True)
                    })
                # Check if paused for human
                if hasattr(event, "route") and event.route == "request_human_approval":
                    is_paused = True
                if hasattr(event, "invocation_id") and event.invocation_id:
                    invocation_id = event.invocation_id
        except Exception as e:
            print(f"Error running {case_id}: {e}")
            
        # 2. If it paused, simulate the human approval
        if is_paused and invocation_id:
            print(f"  Intercepted HITL pause for {case_id}, simulating response...")
            decision = "Approved"
            if "prompt_injection" in case_id:
                decision = "Rejected"
                
            human_reply = types.Content(
                role="user",
                parts=[types.Part.from_text(text=decision)]
            )
            
            # The HITL reply is technically a new turn or part of the same trace
            turn_events.append({"author": "user", "content": human_reply.model_dump(exclude_none=True)})
            
            try:
                async for event in runner.run_async(
                    user_id="eval-user",
                    session_id=session_id,
                    invocation_id=invocation_id,
                    new_message=human_reply
                ):
                    if hasattr(event, "content") and getattr(event, "content"):
                        turn_events.append({
                            "author": "expense_agent",
                            "content": event.content.model_dump(exclude_none=True)
                        })
            except Exception as e:
                print(f"Error resuming {case_id}: {e}")
                
        # Save trace
        case_trace = {
            "eval_case_id": case_id,
            "prompt": prompt,
            "agent_data": {
                "turns": [
                    {
                        "turn_index": 0,
                        "events": turn_events
                    }
                ]
            }
        }
        # Get the final response from the last agent event
        final_response = None
        for evt in reversed(turn_events):
            if evt["author"] == "expense_agent":
                final_response = evt["content"]
                break
        if final_response:
            case_trace["response"] = final_response
            
        traces_output["eval_cases"].append(case_trace)
        
    def clean_dict(d):
        if isinstance(d, dict):
            return {k: clean_dict(v) for k, v in d.items()}
        elif isinstance(d, list):
            return [clean_dict(v) for v in d]
        elif isinstance(d, bytes):
            import base64
            return base64.b64encode(d).decode("utf-8")
        return d

    cleaned_traces = clean_dict(traces_output)
    with open(TRACE_OUTPUT, "w") as f:
        json.dump(cleaned_traces, f, indent=2)
        
    print(f"Successfully generated {len(traces_output['eval_cases'])} traces to {TRACE_OUTPUT}")

if __name__ == "__main__":
    asyncio.run(main())
