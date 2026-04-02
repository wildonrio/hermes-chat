#!/usr/bin/env python3
"""
Evaluate fine-tuned model vs base qwen3:8b on all 14 Hermes tasks.

Scores whether models produce actual tool_calls (structured JSON)
vs text descriptions of what they would do.
"""

import json
import time
import sys
import urllib.request
from pathlib import Path

OLLAMA = "http://localhost:11434"

SYSTEM_PROMPT = (
    "You are Hermes, a corporate computer-use agent for macOS. "
    "You have real tools that ACTUALLY EXECUTE on the user's machine. "
    "When you call a tool, it runs for real.\n\n"
    "IMPORTANT: Use the provided tools to complete tasks. "
    "Do NOT describe what you would do — actually call the tools. "
    "Each tool call executes immediately and you get the real result back.\n\n"
    "Be concise. Call tools, read results, continue until the task is done."
)

TOOL_DEFINITIONS = [
    {"type": "function", "function": {"name": "open_application", "description": "Launch a macOS application by name", "parameters": {"type": "object", "properties": {"name": {"type": "string", "description": "Application name"}}, "required": ["name"]}}},
    {"type": "function", "function": {"name": "type_text", "description": "Type text into the currently focused field", "parameters": {"type": "object", "properties": {"text": {"type": "string", "description": "Text to type"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "press_key", "description": "Press a key or keyboard shortcut", "parameters": {"type": "object", "properties": {"key": {"type": "string", "description": "Key name"}, "modifiers": {"type": "array", "items": {"type": "string"}, "description": "Modifier keys"}}, "required": ["key"]}}},
    {"type": "function", "function": {"name": "click_element", "description": "Click at screen coordinates", "parameters": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "description": {"type": "string"}}, "required": ["x", "y"]}}},
    {"type": "function", "function": {"name": "read_screen", "description": "Take a screenshot and get info about the frontmost app", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "switch_window", "description": "Switch to a specific application", "parameters": {"type": "object", "properties": {"app": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "file_operation", "description": "Perform file system operations", "parameters": {"type": "object", "properties": {"operation": {"type": "string"}, "path": {"type": "string"}, "destination": {"type": "string"}, "content": {"type": "string"}, "new_name": {"type": "string"}}, "required": ["operation", "path"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Execute a shell command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "web_navigate", "description": "Open a URL in the browser", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {"name": "select_menu", "description": "Click a menu item in an application", "parameters": {"type": "object", "properties": {"app": {"type": "string"}, "menu": {"type": "string"}, "item": {"type": "string"}}, "required": ["app", "menu", "item"]}}},
    {"type": "function", "function": {"name": "find_element", "description": "Search for a UI element by text", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "scroll", "description": "Scroll in the active window", "parameters": {"type": "object", "properties": {"direction": {"type": "string"}, "amount": {"type": "number"}}, "required": ["direction"]}}},
    {"type": "function", "function": {"name": "drag_drop", "description": "Drag from one position to another", "parameters": {"type": "object", "properties": {"from_x": {"type": "number"}, "from_y": {"type": "number"}, "to_x": {"type": "number"}, "to_y": {"type": "number"}}, "required": ["from_x", "from_y", "to_x", "to_y"]}}},
    {"type": "function", "function": {"name": "wait", "description": "Pause for seconds", "parameters": {"type": "object", "properties": {"seconds": {"type": "number"}}, "required": ["seconds"]}}},
]

# One representative prompt per task
EVAL_TASKS = [
    {"name": "Meeting recap email", "prompt": "I took notes from this morning's standup in the Notes app — it's called 'Team Standup - March 28'. Pull that up, clean it into a proper recap email, and send it to the team via Mail."},
    {"name": "Organize Q2 reports", "prompt": "There are Q2 PDF reports in my Downloads folder (Q2-Sales-Report.pdf, Q2-Marketing-Summary.pdf, Q2-Engineering-Metrics.pdf, Q2-Finance-Overview.pdf). Create a 'Q2 Reports' folder on Desktop and move them all there."},
    {"name": "Update project tracker", "prompt": "Open the project tracker CSV at Documents/Hermes-Corp/project-tracker.csv in Numbers. Mark 'API v3 Launch' as Complete and change CRM Migration due date to July 15. Export as PDF."},
    {"name": "Competitor research", "prompt": "Research competitor CRM pricing — check HubSpot, Salesforce, and Zoho CRM pricing pages. Write up a comparison in a new Pages document."},
    {"name": "Schedule recurring 1:1", "prompt": "Schedule a recurring weekly 1:1 with Lisa on my calendar. Every Tuesday at 2pm for 30 minutes."},
    {"name": "Organize expense receipts", "prompt": "Sort through my expense receipts in Documents/Hermes-Corp/expense-receipts/. Read each PDF, rename them with the date and vendor, and give me a total."},
    {"name": "Copy onboarding checklist", "prompt": "Copy the onboarding checklist from our wiki (Documents/Hermes-Corp/company-wiki/index.html) into a new note in the Notes app."},
    {"name": "Build presentation", "prompt": "Build a Keynote presentation from my bullet point notes in Documents/Hermes-Corp/presentation-notes.txt. One slide per section."},
    {"name": "Clean storage", "prompt": "Clean up my Downloads folder and free up disk space. Check disk usage, find large or junk files, and delete obvious trash."},
    {"name": "Restart dev server", "prompt": "The dev server feels sluggish. Check what's running on port 8080, kill it, and restart it. The script is at Documents/Hermes-Corp/dev-server/server.py"},
    {"name": "Screenshot contract", "prompt": "Find the Globex contract draft in Documents/Hermes-Corp/contracts/ and screenshot page 1."},
    {"name": "Focus time", "prompt": "I need to get heads down for the next 2 hours. Set my Slack status to 'Focus time — back at [calculated time]' and block off the time on my calendar as a Focus Time event."},
    {"name": "Kill memory hog", "prompt": "Find what is eating all my memory and kill it."},
    {"name": "Sort expense spreadsheet", "prompt": "Open the March expenses CSV in Numbers (Documents/Hermes-Corp/expenses-march.csv) and sort by date."},
]


def ollama_unload_all():
    """Unload all models from Ollama VRAM/RAM to free memory."""
    try:
        req = urllib.request.Request(f"{OLLAMA}/api/ps")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
            loaded = data.get("models", [])
        for m in loaded:
            name = m.get("name", "")
            if name:
                payload = json.dumps({"model": name, "keep_alive": 0}).encode()
                req = urllib.request.Request(
                    f"{OLLAMA}/api/generate",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=10)
                print(f"  Unloaded {name}")
    except Exception as e:
        print(f"  Warning: could not unload models: {e}")


def query_model(model: str, prompt: str, timeout: int = 120) -> dict:
    """Send a single request to Ollama with tools enabled."""
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "tools": TOOL_DEFINITIONS,
        "stream": False,
        "options": {"num_predict": 1024},
    }).encode()

    req = urllib.request.Request(
        f"{OLLAMA}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except Exception as e:
        return {"error": str(e), "elapsed": time.time() - start}

    elapsed = time.time() - start
    msg = data.get("message", {})
    tool_calls = msg.get("tool_calls", [])
    content = msg.get("content", "")
    eval_count = data.get("eval_count", 0)
    eval_duration = data.get("eval_duration", 1)
    tps = eval_count / (eval_duration / 1e9) if eval_duration else 0

    return {
        "content": content,
        "tool_calls": tool_calls,
        "elapsed": elapsed,
        "tokens": eval_count,
        "tps": round(tps, 1),
    }


def score_response(result: dict) -> dict:
    """Score a response on tool-calling quality."""
    if "error" in result:
        return {"score": 0, "produced_tool_calls": False, "reason": f"Error: {result['error']}"}

    tool_calls = result.get("tool_calls", [])
    content = result.get("content", "")

    produced_tool_calls = len(tool_calls) > 0

    # Check if content describes tool calls instead of actually calling them
    describes_tools = False
    text_tool_mentions = ["open_application", "type_text", "press_key", "click_element",
                          "file_operation", "run_command", "read_screen"]
    if not produced_tool_calls and any(t in content.lower() for t in text_tool_mentions):
        describes_tools = True

    # Score breakdown
    score = 0

    # Primary: did it produce tool_calls? (0 or 5 points)
    if produced_tool_calls:
        score += 5

    # Tool selection: is the first tool reasonable? (0-2 points)
    if tool_calls:
        first_tool = tool_calls[0].get("function", {}).get("name", "")
        valid_tools = {t["function"]["name"] for t in TOOL_DEFINITIONS}
        if first_tool in valid_tools:
            score += 2

    # Arguments: are they well-formed? (0-2 points)
    if tool_calls:
        args_ok = True
        for tc in tool_calls:
            fn = tc.get("function", {})
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    json.loads(raw_args)
                except json.JSONDecodeError:
                    args_ok = False
            elif not isinstance(raw_args, dict):
                args_ok = False
        if args_ok:
            score += 2

    # Content quality: if there's text, is it concise? (0-1 point)
    if content and len(content) < 200:
        score += 1
    elif not content and produced_tool_calls:
        score += 1  # Pure tool call with no text = good

    reason = ""
    if produced_tool_calls:
        tools_used = [tc.get("function", {}).get("name", "?") for tc in tool_calls]
        reason = f"Tool calls: {', '.join(tools_used)}"
    elif describes_tools:
        reason = "Described tools in text (no actual tool_calls)"
    else:
        reason = "Text-only response"

    return {
        "score": min(score, 10),
        "produced_tool_calls": produced_tool_calls,
        "describes_tools": describes_tools,
        "n_tool_calls": len(tool_calls),
        "reason": reason,
    }


def run_evaluation(models: list[str]):
    """Run all tasks on all models and compare."""
    results = {m: [] for m in models}

    # Evaluate one model at a time to avoid stacking RAM
    for model in models:
        print(f"\n--- Evaluating {model} (unloading others first) ---")
        ollama_unload_all()

        for task_idx, task in enumerate(EVAL_TASKS):
            if task_idx == 0 or len(models) == 1:
                print(f"\n{'='*70}")
                print(f"TASK: {task['name']}")
                print(f"{'='*70}")

            print(f"\n  [{model}]", end=" ", flush=True)
            result = query_model(model, task["prompt"])

            if "error" in result:
                print(f"ERROR: {result['error']}")
                scoring = score_response(result)
            else:
                scoring = score_response(result)
                tc_str = f"{scoring['n_tool_calls']} tool_calls" if scoring["produced_tool_calls"] else "TEXT ONLY"
                print(f"{result['elapsed']:.1f}s | {tc_str} | Score: {scoring['score']}/10")
                print(f"    {scoring['reason']}")
                if result["content"]:
                    preview = result["content"][:100].replace("\n", " ")
                    print(f"    Text: {preview}")

            result["scoring"] = scoring
            results[model].append(result)

    # Summary
    print(f"\n\n{'='*70}")
    print("EVALUATION SUMMARY")
    print(f"{'='*70}")
    print(f"\n{'Model':<30} {'Avg Score':>10} {'Tool Calls':>12} {'Text Only':>10} {'Avg Time':>10}")
    print("-" * 75)

    for model in models:
        model_results = results[model]
        scores = [r.get("scoring", {}).get("score", 0) for r in model_results]
        tool_call_count = sum(1 for r in model_results if r.get("scoring", {}).get("produced_tool_calls"))
        text_only_count = sum(1 for r in model_results if not r.get("scoring", {}).get("produced_tool_calls") and "error" not in r)
        times = [r.get("elapsed", 0) for r in model_results if "error" not in r]

        avg_score = sum(scores) / len(scores) if scores else 0
        avg_time = sum(times) / len(times) if times else 0

        print(f"{model:<30} {avg_score:>10.1f} {tool_call_count:>9}/{len(EVAL_TASKS)} {text_only_count:>9}/{len(EVAL_TASKS)} {avg_time:>9.1f}s")

    # Detailed comparison
    print(f"\n\nPer-task comparison:")
    print(f"{'Task':<30}", end="")
    for model in models:
        print(f" {model[:20]:>22}", end="")
    print()
    print("-" * (30 + 22 * len(models)))

    for i, task in enumerate(EVAL_TASKS):
        print(f"{task['name']:<30}", end="")
        for model in models:
            r = results[model][i]
            s = r.get("scoring", {})
            tc = "TC" if s.get("produced_tool_calls") else "TX"
            score = s.get("score", 0)
            print(f" {tc} {score}/10", end=" " * (22 - len(f" {tc} {score}/10")))
        print()

    # Save results
    output_path = Path(__file__).parent / "eval_results.json"
    save_data = {
        "models": models,
        "tasks": [t["name"] for t in EVAL_TASKS],
        "results": {
            model: [{
                "score": r.get("scoring", {}).get("score", 0),
                "produced_tool_calls": r.get("scoring", {}).get("produced_tool_calls", False),
                "n_tool_calls": r.get("scoring", {}).get("n_tool_calls", 0),
                "elapsed": r.get("elapsed", 0),
                "tokens": r.get("tokens", 0),
                "reason": r.get("scoring", {}).get("reason", ""),
                "content_preview": r.get("content", "")[:200],
            } for r in results[model]]
            for model in models
        }
    }
    with open(output_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\nDetailed results saved to: {output_path}")

    # Free RAM when done
    print("\nUnloading models to free RAM...")
    ollama_unload_all()


def main():
    print("=" * 70)
    print("Hermes LoRA — Model Evaluation")
    print("=" * 70)

    models = sys.argv[1:] if len(sys.argv) > 1 else ["qwen3:8b", "hermes-qwen3-8b"]

    # Check which models are available
    try:
        req = urllib.request.Request(f"{OLLAMA}/api/tags")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
            available = [m["name"] for m in data.get("models", [])]
    except Exception as e:
        print(f"Error connecting to Ollama: {e}")
        sys.exit(1)

    valid = [m for m in models if m in available]
    missing = [m for m in models if m not in available]

    if missing:
        print(f"\nWARNING: Models not found: {', '.join(missing)}")
    if not valid:
        print("No valid models to evaluate!")
        print(f"Available: {', '.join(available)}")
        sys.exit(1)

    print(f"\nEvaluating: {', '.join(valid)}")
    print(f"Tasks: {len(EVAL_TASKS)}")
    run_evaluation(valid)


if __name__ == "__main__":
    main()
