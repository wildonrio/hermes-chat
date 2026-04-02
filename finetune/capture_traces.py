#!/usr/bin/env python3
"""
Capture tool-call traces from gemma4:26b teacher model.

Sends each of the 14 Hermes tasks (plus rephrased variants) to gemma4:26b
via Ollama with tools enabled. The tool server at localhost:9999 executes
real commands. Full conversation traces are saved as mlx-lm tools JSONL.
"""

import json
import time
import random
import urllib.request
from pathlib import Path

OLLAMA = "http://localhost:11434"
TOOLS_SERVER = "http://localhost:9999"
TEACHER_MODEL = "gemma4:26b"
MAX_TOOL_ROUNDS = 15
OUTPUT_DIR = Path(__file__).parent / "data"

SYSTEM_PROMPT = (
    "You are Hermes, a corporate computer-use agent for macOS. "
    "You have real tools that ACTUALLY EXECUTE on the user's machine. "
    "When you call a tool, it runs for real.\n\n"
    "IMPORTANT: Use the provided tools to complete tasks. "
    "Do NOT describe what you would do — actually call the tools. "
    "Each tool call executes immediately and you get the real result back.\n\n"
    "Be concise. Call tools, read results, continue until the task is done."
)

# Ollama-format tool definitions (same 14 from hermes-chat.html)
TOOL_DEFINITIONS = [
    {"type": "function", "function": {"name": "open_application", "description": "Launch a macOS application by name", "parameters": {"type": "object", "properties": {"name": {"type": "string", "description": "Application name, e.g. \"Safari\", \"Mail\", \"Notes\""}}, "required": ["name"]}}},
    {"type": "function", "function": {"name": "type_text", "description": "Type text into the currently focused field", "parameters": {"type": "object", "properties": {"text": {"type": "string", "description": "Text to type"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "press_key", "description": "Press a key or keyboard shortcut", "parameters": {"type": "object", "properties": {"key": {"type": "string", "description": "Key name: return, tab, escape, space, delete, up, down, left, right, or a letter"}, "modifiers": {"type": "array", "items": {"type": "string"}, "description": "Modifier keys: cmd, shift, alt, ctrl"}}, "required": ["key"]}}},
    {"type": "function", "function": {"name": "click_element", "description": "Click at screen coordinates", "parameters": {"type": "object", "properties": {"x": {"type": "number", "description": "X coordinate"}, "y": {"type": "number", "description": "Y coordinate"}, "description": {"type": "string", "description": "What you are clicking on"}}, "required": ["x", "y"]}}},
    {"type": "function", "function": {"name": "read_screen", "description": "Take a screenshot and get info about the frontmost app and window", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "switch_window", "description": "Switch to a specific application or previous window", "parameters": {"type": "object", "properties": {"app": {"type": "string", "description": "App name to switch to. Leave empty for Cmd+Tab."}}}}},
    {"type": "function", "function": {"name": "file_operation", "description": "Perform file system operations", "parameters": {"type": "object", "properties": {"operation": {"type": "string", "description": "One of: create_folder, move, copy, delete, list, read, write, rename"}, "path": {"type": "string", "description": "File or folder path (use ~ for home)"}, "destination": {"type": "string", "description": "Destination path (for move/copy)"}, "content": {"type": "string", "description": "Content to write (for write operation)"}, "new_name": {"type": "string", "description": "New filename (for rename)"}}, "required": ["operation", "path"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Execute a shell/terminal command and get output", "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "Shell command to run"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "web_navigate", "description": "Open a URL in the default browser", "parameters": {"type": "object", "properties": {"url": {"type": "string", "description": "URL to open"}}, "required": ["url"]}}},
    {"type": "function", "function": {"name": "select_menu", "description": "Click a menu item in an application", "parameters": {"type": "object", "properties": {"app": {"type": "string", "description": "Application name"}, "menu": {"type": "string", "description": "Menu name (e.g. File, Edit)"}, "item": {"type": "string", "description": "Menu item name"}}, "required": ["app", "menu", "item"]}}},
    {"type": "function", "function": {"name": "find_element", "description": "Search for a UI element by text in the frontmost app", "parameters": {"type": "object", "properties": {"text": {"type": "string", "description": "Text to search for in UI elements"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "scroll", "description": "Scroll in the active window", "parameters": {"type": "object", "properties": {"direction": {"type": "string", "description": "up or down"}, "amount": {"type": "number", "description": "Scroll amount (default 5)"}}, "required": ["direction"]}}},
    {"type": "function", "function": {"name": "drag_drop", "description": "Drag from one position to another", "parameters": {"type": "object", "properties": {"from_x": {"type": "number"}, "from_y": {"type": "number"}, "to_x": {"type": "number"}, "to_y": {"type": "number"}}, "required": ["from_x", "from_y", "to_x", "to_y"]}}},
    {"type": "function", "function": {"name": "wait", "description": "Pause for a number of seconds (max 10)", "parameters": {"type": "object", "properties": {"seconds": {"type": "number", "description": "Seconds to wait"}}, "required": ["seconds"]}}},
]

# The 14 test tasks + variants for richer training data
TASKS = [
    {
        "name": "meeting_recap_email",
        "prompts": [
            "I took notes from this morning's standup in the Notes app — it's called 'Team Standup - March 28'. Pull that up, clean it into a proper recap email, and send it to the team via Mail.",
            "Open the 'Team Standup - March 28' note in Notes, summarize the key points, compose a recap email in Mail and send it to team@acme.com.",
            "Turn my standup notes from Notes into a polished email. The note is 'Team Standup - March 28'. Send it via Mail.",
            "Check the Notes app for 'Team Standup - March 28', draft a recap email from those notes, and send it using Mail.",
            "Pull up my standup notes from March 28 in Notes, rewrite them into a professional recap email, and send to the team in Mail.",
        ]
    },
    {
        "name": "organize_q2_reports",
        "prompts": [
            "There are Q2 PDF reports in my Downloads folder (Q2-Sales-Report.pdf, Q2-Marketing-Summary.pdf, Q2-Engineering-Metrics.pdf, Q2-Finance-Overview.pdf). Create a 'Q2 Reports' folder on Desktop and move them all there.",
            "Move the four Q2 report PDFs from Downloads to a new 'Q2 Reports' folder on my Desktop.",
            "Organize my Q2 PDFs: create a folder called 'Q2 Reports' on the Desktop, then move Q2-Sales-Report.pdf, Q2-Marketing-Summary.pdf, Q2-Engineering-Metrics.pdf, and Q2-Finance-Overview.pdf from Downloads into it.",
            "I need the Q2 reports organized. Create ~/Desktop/Q2 Reports/ and move all the Q2 PDFs from Downloads there.",
            "Round up the Q2 report files from my Downloads — Sales, Marketing, Engineering, and Finance — and put them in a new Desktop folder called Q2 Reports.",
        ]
    },
    {
        "name": "update_project_tracker",
        "prompts": [
            "Open the project tracker CSV at Documents/Hermes-Corp/project-tracker.csv in Numbers. Mark 'API v3 Launch' as Complete and change CRM Migration due date to July 15. Export as PDF.",
            "Update the project tracker: open project-tracker.csv in Numbers, set API v3 Launch to Complete, change CRM Migration due date to July 15, and export a PDF.",
            "I need to update our project tracker. The CSV is at Documents/Hermes-Corp/project-tracker.csv. Open it in Numbers, mark API v3 Launch as done, push CRM Migration to July 15, then export as PDF.",
            "Open project-tracker.csv in Numbers, update the API v3 Launch status to Complete and the CRM Migration due date to 2025-07-15, then save as PDF.",
            "Update our project tracker spreadsheet (Documents/Hermes-Corp/project-tracker.csv): API v3 Launch is complete, CRM Migration is now due July 15. Open in Numbers and export PDF.",
        ]
    },
    {
        "name": "competitor_research",
        "prompts": [
            "Research competitor CRM pricing — check HubSpot, Salesforce, and Zoho CRM pricing pages. Write up a comparison in a new Pages document.",
            "I need a competitive pricing analysis. Look up CRM pricing for HubSpot, Salesforce, and Zoho on the web, then create a comparison document in Pages.",
            "Open Safari and research CRM pricing from HubSpot, Salesforce, and Zoho. Compile your findings in a new Pages document.",
            "Check the pricing pages for HubSpot CRM, Salesforce, and Zoho CRM. Summarize the plans and prices in a Pages doc.",
            "Do a quick competitor analysis: look up pricing for HubSpot, Salesforce, and Zoho CRM, then write a comparison in Pages.",
        ]
    },
    {
        "name": "schedule_recurring_meeting",
        "prompts": [
            "Schedule a recurring weekly 1:1 with Lisa on my calendar. Every Tuesday at 2pm for 30 minutes.",
            "Set up a weekly 1:1 with Lisa in Calendar — Tuesdays at 2:00 PM, 30 minutes, recurring.",
            "Create a recurring calendar event: weekly 1:1 with Lisa, every Tuesday 2pm-2:30pm.",
            "Add a recurring 1:1 meeting with Lisa to my calendar. Every Tuesday from 2:00 to 2:30 PM.",
            "I need a standing 1:1 with Lisa. Schedule it on Calendar for every Tuesday at 2pm, 30 min.",
        ]
    },
    {
        "name": "organize_expense_receipts",
        "prompts": [
            "Sort through my expense receipts in Documents/Hermes-Corp/expense-receipts/. Read each PDF, rename them with the date and vendor, and give me a total.",
            "Go through the expense receipt PDFs in Documents/Hermes-Corp/expense-receipts/, figure out dates and vendors from each one, rename them accordingly, and total up the amounts.",
            "I need my expense receipts organized. Check each PDF in Documents/Hermes-Corp/expense-receipts/, rename with date-vendor format, and calculate the total.",
            "Process my expense receipts folder (Documents/Hermes-Corp/expense-receipts/). Read each receipt, rename files to date_vendor format, sum up the total expenses.",
            "Help me organize expense-receipts/. Read each PDF, rename to YYYY-MM-DD_Vendor.pdf, and tell me the grand total.",
        ]
    },
    {
        "name": "copy_onboarding_checklist",
        "prompts": [
            "Copy the onboarding checklist from our wiki (Documents/Hermes-Corp/company-wiki/index.html) into a new note in the Notes app.",
            "Open our company wiki at Documents/Hermes-Corp/company-wiki/index.html, find the onboarding checklist, and copy it into Notes.",
            "I need the onboarding checklist from the wiki (company-wiki/index.html) saved in Notes as a new note.",
            "Read the onboarding checklist from Documents/Hermes-Corp/company-wiki/index.html and create a new note in Notes with that content.",
            "Extract the onboarding checklist from our wiki HTML page and put it in a new Apple Notes note.",
        ]
    },
    {
        "name": "build_presentation",
        "prompts": [
            "Build a Keynote presentation from my bullet point notes in Documents/Hermes-Corp/presentation-notes.txt. One slide per section.",
            "Turn presentation-notes.txt into a Keynote presentation. Each section should be its own slide.",
            "Create a Keynote deck from Documents/Hermes-Corp/presentation-notes.txt. Read the notes and make a slide for each section.",
            "I have bullet points in presentation-notes.txt. Build a Keynote presentation from them, one slide per section heading.",
            "Open presentation-notes.txt, then create a Keynote presentation based on those notes with appropriate slides.",
        ]
    },
    {
        "name": "clean_storage",
        "prompts": [
            "Clean up my Downloads folder and free up disk space. Check disk usage, find large or junk files, and delete obvious trash.",
            "I'm low on storage. Check disk usage, look through Downloads for large/old files, and clean up what's safe to delete.",
            "Help me free up disk space. Check how much space I have, find large files in Downloads, and clean up junk.",
            "Do a storage cleanup: check disk space, list big files in ~/Downloads, and remove obvious junk files.",
            "My disk is getting full. Check usage with df, find the biggest files in Downloads, and delete temp/junk files.",
        ]
    },
    {
        "name": "restart_dev_server",
        "prompts": [
            "The dev server feels sluggish. Check what's running on port 8080, kill it, and restart it. The script is at Documents/Hermes-Corp/dev-server/server.py",
            "Something's wrong with the dev server on port 8080. Find the process, kill it, and restart server.py from Documents/Hermes-Corp/dev-server/.",
            "Restart the dev server: check port 8080, kill whatever's there, then start Documents/Hermes-Corp/dev-server/server.py again.",
            "The dev server at port 8080 is hanging. Kill the process and relaunch it from Documents/Hermes-Corp/dev-server/server.py.",
            "Check port 8080, kill the stuck process, and restart the dev server script at Hermes-Corp/dev-server/server.py.",
        ]
    },
    {
        "name": "screenshot_contract",
        "prompts": [
            "Find the Globex contract draft in Documents/Hermes-Corp/contracts/ and screenshot page 1.",
            "Open the Globex contract from Documents/Hermes-Corp/contracts/ in Preview and take a screenshot of the first page.",
            "I need a screenshot of page 1 of the Globex contract. It's in Documents/Hermes-Corp/contracts/.",
            "Locate the Globex contract PDF in Documents/Hermes-Corp/contracts/, open it, and screenshot the first page.",
            "Take a screenshot of page 1 from the Globex contract in Hermes-Corp/contracts/.",
        ]
    },
    {
        "name": "focus_time",
        "prompts": [
            "I need to get heads down for the next 2 hours. Set my Slack status to 'Focus time — back at [calculated time]' and block off the time on my calendar as a Focus Time event.",
            "Set up focus mode: update my Slack status to show I'm busy for 2 hours, and create a 2-hour Focus Time event on Calendar.",
            "I'm going into focus mode. Set Slack status to 'Focus time — back at [2 hours from now]' and add a 2-hour Calendar block.",
            "Block off the next 2 hours as focus time. Set Slack status and create a Calendar event.",
            "Enable focus mode: Slack status to 'Focus time — back at [time]' and a 2-hour block on my calendar.",
        ]
    },
    {
        "name": "kill_memory_hog",
        "prompts": [
            "Find what is eating all my memory and kill it.",
            "My Mac is running slow. Check what's using the most memory and kill the top offender.",
            "Something is hogging all my RAM. Find the process and kill it.",
            "Check Activity Monitor or top for memory hogs and kill the worst one.",
            "My system is lagging. Find the biggest memory consumer and terminate it.",
        ]
    },
    {
        "name": "sort_expense_spreadsheet",
        "prompts": [
            "Open the March expenses CSV in Numbers (Documents/Hermes-Corp/expenses-march.csv) and sort by date.",
            "Open expenses-march.csv in Numbers and sort all rows by the date column.",
            "I need the March expenses sorted by date. Open the CSV in Numbers and sort it.",
            "Open Documents/Hermes-Corp/expenses-march.csv in Numbers, sort by date, and save.",
            "Sort the expenses-march.csv file by date column in Numbers.",
        ]
    },
]


def execute_tool(name: str, args: dict) -> str:
    """Execute a tool via the tool server."""
    payload = json.dumps({"name": name, "arguments": args}).encode()
    req = urllib.request.Request(
        f"{TOOLS_SERVER}/execute",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
            return data.get("result", "No result")
    except Exception as e:
        return f"ERROR: {e}"


def query_teacher(messages: list) -> dict:
    """Send messages to gemma4:26b with tools and return the response."""
    payload = json.dumps({
        "model": TEACHER_MODEL,
        "messages": messages,
        "tools": TOOL_DEFINITIONS,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        f"{OLLAMA}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def run_task(prompt: str) -> list | None:
    """Run a single task through the teacher model with tool execution.

    Returns the full conversation (list of messages) or None on failure.
    """
    conversation = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    for round_num in range(MAX_TOOL_ROUNDS):
        try:
            data = query_teacher(conversation)
        except Exception as e:
            print(f"    ERROR querying teacher: {e}")
            return None

        assistant_msg = data.get("message", {})
        tool_calls = assistant_msg.get("tool_calls")
        content = assistant_msg.get("content", "")

        # Build the assistant message for the conversation
        conv_entry = {"role": "assistant"}
        if content:
            conv_entry["content"] = content
        if tool_calls:
            conv_entry["tool_calls"] = tool_calls

        conversation.append(conv_entry)

        if not tool_calls:
            # Model finished (no more tool calls)
            if not content:
                conv_entry["content"] = "Task completed."
            break

        # Execute each tool call and add results
        for tc in tool_calls:
            fn = tc.get("function", {})
            tool_name = fn.get("name", "")
            raw_args = fn.get("arguments", {})
            tool_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args

            result = execute_tool(tool_name, tool_args)
            print(f"    [{tool_name}] → {result[:80]}")

            conversation.append({"role": "tool", "content": result})

    return conversation


def conversation_to_mlx_jsonl(conversation: list) -> dict:
    """Convert an Ollama conversation trace to mlx-lm tools JSONL format.

    mlx-lm expects:
    {
      "messages": [...],
      "tools": [<tool defs in OpenAI format>]
    }

    Assistant tool_calls use OpenAI format:
    {"role": "assistant", "tool_calls": [{"id": "N", "type": "function", "function": {"name": ..., "arguments": "..."}}]}

    Tool results:
    {"role": "tool", "tool_call_id": "N", "content": "..."}
    """
    messages = []
    call_counter = 0

    for msg in conversation:
        role = msg.get("role")

        if role == "system":
            messages.append({"role": "system", "content": msg["content"]})

        elif role == "user":
            messages.append({"role": "user", "content": msg["content"]})

        elif role == "assistant":
            tool_calls = msg.get("tool_calls")
            content = msg.get("content", "")

            if tool_calls:
                formatted_calls = []
                for tc in tool_calls:
                    call_counter += 1
                    fn = tc.get("function", {})
                    raw_args = fn.get("arguments", {})
                    args_str = json.dumps(raw_args) if isinstance(raw_args, dict) else raw_args
                    formatted_calls.append({
                        "id": str(call_counter),
                        "type": "function",
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": args_str,
                        }
                    })
                entry = {"role": "assistant", "tool_calls": formatted_calls}
                if content:
                    entry["content"] = content
                messages.append(entry)
            else:
                messages.append({"role": "assistant", "content": content})

        elif role == "tool":
            # Match to the most recent unmatched tool call
            messages.append({
                "role": "tool",
                "tool_call_id": str(call_counter),
                "content": msg.get("content", ""),
            })

    # Convert tool definitions to OpenAI format
    tools = []
    for td in TOOL_DEFINITIONS:
        tools.append({
            "type": "function",
            "function": td["function"],
        })

    return {"messages": messages, "tools": tools}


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


def check_tool_server() -> bool:
    """Check if the tool server is running."""
    try:
        req = urllib.request.Request(f"{TOOLS_SERVER}/health")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read())
            return data.get("status") == "ok"
    except Exception:
        return False


def check_teacher_model() -> bool:
    """Check if the teacher model is available in Ollama."""
    try:
        req = urllib.request.Request(f"{OLLAMA}/api/tags")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
            models = [m["name"] for m in data.get("models", [])]
            return TEACHER_MODEL in models
    except Exception:
        return False


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / "teacher_traces.jsonl"

    # Pre-flight checks
    print("=" * 60)
    print("Hermes LoRA — Teacher Trace Capture")
    print("=" * 60)

    print(f"\nTeacher model: {TEACHER_MODEL}")
    print(f"Tool server:   {TOOLS_SERVER}")
    print(f"Output:        {output_file}")

    # Free RAM: unload any models sitting in memory before we start
    print("\nUnloading any resident models to free RAM...")
    ollama_unload_all()

    if not check_teacher_model():
        print(f"\nERROR: Teacher model '{TEACHER_MODEL}' not found in Ollama.")
        print("Run: ollama pull gemma4:26b")
        return

    if not check_tool_server():
        print(f"\nERROR: Tool server not running at {TOOLS_SERVER}")
        print("Start the Hermes tools server first.")
        return

    print(f"\n{len(TASKS)} tasks × ~{sum(len(t['prompts']) for t in TASKS)} total prompts")

    traces = []
    total_prompts = 0
    successful = 0
    failed = 0

    for task_idx, task in enumerate(TASKS):
        print(f"\n{'='*60}")
        print(f"Task {task_idx+1}/{len(TASKS)}: {task['name']}")
        print(f"{'='*60}")

        for prompt_idx, prompt in enumerate(task["prompts"]):
            total_prompts += 1
            print(f"\n  Variant {prompt_idx+1}/{len(task['prompts'])}: {prompt[:60]}...")

            conversation = run_task(prompt)

            if conversation is None:
                print("  FAILED — skipping")
                failed += 1
                continue

            # Count tool calls in conversation
            tool_call_count = sum(
                len(m.get("tool_calls", []))
                for m in conversation
                if m.get("role") == "assistant" and m.get("tool_calls")
            )

            if tool_call_count == 0:
                print("  WARNING: No tool calls — model only produced text")
                failed += 1
                continue

            # Convert to training format
            example = conversation_to_mlx_jsonl(conversation)
            traces.append(example)
            successful += 1
            print(f"  OK — {tool_call_count} tool calls, {len(conversation)} messages")

            # Brief pause to avoid hammering Ollama
            time.sleep(1)

    # Write output
    with open(output_file, "w") as f:
        for trace in traces:
            f.write(json.dumps(trace) + "\n")

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Total prompts:  {total_prompts}")
    print(f"Successful:     {successful}")
    print(f"Failed:         {failed}")
    print(f"Output:         {output_file}")
    print(f"File size:      {output_file.stat().st_size / 1024:.1f} KB")

    # Free RAM: unload teacher model now that we're done
    print("\nUnloading teacher model to free RAM...")
    ollama_unload_all()


if __name__ == "__main__":
    main()
