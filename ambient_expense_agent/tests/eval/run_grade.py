import os
import sys
import json
import yaml
import datetime
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rich.console import Console
from rich.table import Table

# Load env variables
load_dotenv()

TRACE_FILE = "artifacts/traces/generated_traces.json"
CONFIG_FILE = "tests/eval/eval_config.yaml"
OUTPUT_DIR = "artifacts/grade_results"

def run_evaluation():
    console = Console()
    
    if not os.path.exists(TRACE_FILE):
        console.print(f"[red]Error: Trace file not found at {TRACE_FILE}[/red]")
        sys.exit(1)
        
    if not os.path.exists(CONFIG_FILE):
        console.print(f"[red]Error: Config file not found at {CONFIG_FILE}[/red]")
        sys.exit(1)

    console.print(f"Loading trace file: [cyan]{TRACE_FILE}[/cyan]")
    with open(TRACE_FILE, "r") as f:
        traces = json.load(f)
        
    console.print(f"Loading config file: [cyan]{CONFIG_FILE}[/cyan]")
    with open(CONFIG_FILE, "r") as f:
        config = yaml.safe_load(f)

    metrics_to_run = config.get("metrics_to_run", [])
    custom_metrics = {m["name"]: m for m in config.get("custom_metrics", [])}
    
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        console.print("[red]Error: GOOGLE_API_KEY not found in environment.[/red]")
        sys.exit(1)
        
    client = genai.Client(api_key=api_key)
    
    eval_cases = traces.get("eval_cases", [])
    console.print(f"Loaded [green]{len(eval_cases)}[/green] evaluation cases.")
    console.print(f"Running metrics: [cyan]{', '.join(metrics_to_run)}[/cyan]\n")

    results_by_case = []
    summary_scores = {metric: [] for metric in metrics_to_run}

    for case in eval_cases:
        case_id = case["eval_case_id"]
        prompt_text = json.dumps(case.get("prompt", {}))
        agent_data_text = json.dumps(case.get("agent_data", {}))
        
        console.print(f"Grading case: [bold yellow]{case_id}[/bold yellow]...")
        case_results = {
            "eval_case_id": case_id,
            "metrics": {}
        }
        
        for metric_name in metrics_to_run:
            metric_def = custom_metrics.get(metric_name)
            if not metric_def:
                continue
                
            prompt_template = metric_def.get("prompt_template", "")
            # Substitute variables
            judge_prompt = prompt_template.replace("{prompt}", prompt_text).replace("{agent_data}", agent_data_text)
            
            # Request structured grading output from Gemini with retries and rate limit sleep
            import time
            max_retries = 5
            backoff = 15
            score = 1
            explanation = "Failed to obtain score due to API errors."
            
            for attempt in range(max_retries):
                try:
                    # Respect rate limits on Free Tier
                    time.sleep(12)
                    response = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=judge_prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=types.Schema(
                                type=types.Type.OBJECT,
                                properties={
                                    "score": types.Schema(type=types.Type.INTEGER, description="Score from 1 to 5"),
                                    "explanation": types.Schema(type=types.Type.STRING, description="Detailed explanation for the score")
                                },
                                required=["score", "explanation"]
                            ),
                            temperature=0.0
                        )
                    )
                    
                    grade_res = json.loads(response.text)
                    score = grade_res.get("score", 1)
                    explanation = grade_res.get("explanation", "")
                    break  # Success, exit retry loop
                except Exception as e:
                    console.print(f"  [yellow]Attempt {attempt + 1} failed for {metric_name}: {e}. Retrying in {backoff}s...[/yellow]")
                    time.sleep(backoff)
                    backoff *= 2
                
            case_results["metrics"][metric_name] = {
                "score": score,
                "explanation": explanation
            }
            summary_scores[metric_name].append(score)
            console.print(f"  - {metric_name}: [bold green]{score}/5[/bold green] (Explanation: {explanation})")
            
        results_by_case.append(case_results)
        console.print("")

    # Print summary table
    table = Table(title="Evaluation Summary", show_header=True, header_style="bold magenta")
    table.add_column("Metric Name", style="cyan")
    table.add_column("Mean Score", style="green", justify="right")
    
    for metric_name, scores in summary_scores.items():
        mean_score = sum(scores) / len(scores) if scores else 0.0
        table.add_row(metric_name, f"{mean_score:.2f}")
        
    console.print(table)
    
    # Save artifacts
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(OUTPUT_DIR, f"results_{timestamp}.json")
    
    output_data = {
        "timestamp": timestamp,
        "summary": {m: sum(s)/len(s) if s else 0.0 for m, s in summary_scores.items()},
        "cases": results_by_case
    }
    
    with open(json_path, "w") as f:
        json.dump(output_data, f, indent=2)
        
    console.print(f"\n[green]Saved evaluation results to {json_path}[/green]")

if __name__ == "__main__":
    run_evaluation()
