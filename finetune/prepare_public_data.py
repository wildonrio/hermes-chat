#!/usr/bin/env python3
"""
Download and convert public function-calling datasets to mlx-lm tools JSONL.

Datasets:
  1. NousResearch/hermes-function-calling-v1 (~11K examples)
  2. glaiveai/glaive-function-calling-v2 (filtered subset ~5K)
"""

import json
import re
from pathlib import Path

from datasets import load_dataset

OUTPUT_DIR = Path(__file__).parent / "data"


def convert_hermes_fc(max_examples: int = 11000) -> list[dict]:
    """Convert NousResearch/hermes-function-calling-v1 to mlx-lm tools format.

    This dataset has a 'conversations' field with role/content pairs
    and a 'tools' field with tool definitions.
    """
    print("Downloading NousResearch/hermes-function-calling-v1...")
    ds = load_dataset("NousResearch/hermes-function-calling-v1", split="train")
    print(f"  Loaded {len(ds)} examples")

    # Inspect first example to understand format
    first = ds[0]
    print(f"  Fields: {list(first.keys())}")

    converted = []
    skipped = 0

    for i, example in enumerate(ds):
        if len(converted) >= max_examples:
            break

        try:
            conversations = example.get("conversations", [])
            if not conversations:
                skipped += 1
                continue

            messages = []
            tools = []
            has_tool_call = False
            call_counter = 0

            for msg in conversations:
                role = msg.get("from", msg.get("role", ""))
                content = msg.get("value", msg.get("content", ""))

                if not role or content is None:
                    continue

                # Map roles
                if role in ("system", "instruction"):
                    # Try to extract tool definitions from system message
                    if "functions" in content.lower() or "tools" in content.lower():
                        # Try to parse tool defs from system prompt
                        parsed_tools = _extract_tools_from_system(content)
                        if parsed_tools:
                            tools = parsed_tools
                            # Clean the system prompt to remove tool defs
                            clean_content = _clean_system_prompt(content)
                            if clean_content:
                                messages.append({"role": "system", "content": clean_content})
                            continue
                    messages.append({"role": "system", "content": content})

                elif role in ("human", "user"):
                    messages.append({"role": "user", "content": content})

                elif role in ("gpt", "assistant"):
                    # Check if this is a tool call
                    if "<tool_call>" in content or "function_call" in content:
                        has_tool_call = True
                        parsed = _parse_tool_call(content)
                        if parsed:
                            call_counter += 1
                            messages.append({
                                "role": "assistant",
                                "tool_calls": [{
                                    "id": str(call_counter),
                                    "type": "function",
                                    "function": {
                                        "name": parsed["name"],
                                        "arguments": json.dumps(parsed["arguments"]),
                                    }
                                }]
                            })
                        else:
                            messages.append({"role": "assistant", "content": content})
                    else:
                        messages.append({"role": "assistant", "content": content})

                elif role in ("tool", "function_response", "tool_response"):
                    has_tool_call = True
                    tool_content = _extract_tool_result(content)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": str(call_counter),
                        "content": tool_content,
                    })

            # Quality filter: must have at least user + assistant + some tool interaction
            if len(messages) < 3:
                skipped += 1
                continue

            if not has_tool_call:
                skipped += 1
                continue

            entry = {"messages": messages}
            if tools:
                entry["tools"] = tools

            converted.append(entry)

        except Exception as e:
            skipped += 1
            if skipped <= 5:
                print(f"  Warning: skipped example {i}: {e}")

    print(f"  Converted: {len(converted)}, Skipped: {skipped}")
    return converted


def convert_glaive_fc(max_examples: int = 5000) -> list[dict]:
    """Convert glaiveai/glaive-function-calling-v2 to mlx-lm tools format.

    This dataset typically has 'system', 'chat' fields with function definitions
    embedded in the system prompt.
    """
    print("Downloading glaiveai/glaive-function-calling-v2...")
    try:
        ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
    except Exception as e:
        print(f"  Could not load glaive dataset: {e}")
        print("  Trying alternative name...")
        try:
            ds = load_dataset("glaiveai/glaive-function-calling-v2-sharegpt", split="train")
        except Exception as e2:
            print(f"  Also failed: {e2}")
            print("  Skipping Glaive dataset.")
            return []

    print(f"  Loaded {len(ds)} examples")
    first = ds[0]
    print(f"  Fields: {list(first.keys())}")

    converted = []
    skipped = 0

    for i, example in enumerate(ds):
        if len(converted) >= max_examples:
            break

        try:
            messages = []
            tools = []
            has_tool_call = False
            call_counter = 0

            # Glaive format: 'system' field has tool defs, 'chat' has the conversation
            system_text = example.get("system", "")
            chat_text = example.get("chat", "")

            if not chat_text:
                skipped += 1
                continue

            # Extract tools from system
            if system_text:
                parsed_tools = _extract_tools_from_system(system_text)
                if parsed_tools:
                    tools = parsed_tools
                clean = _clean_system_prompt(system_text)
                if clean:
                    messages.append({"role": "system", "content": clean})

            # Parse chat into turns
            turns = _parse_glaive_chat(chat_text)
            for role, content in turns:
                if role == "user":
                    messages.append({"role": "user", "content": content})
                elif role == "assistant":
                    if "<functioncall>" in content or "<tool_call>" in content:
                        has_tool_call = True
                        parsed = _parse_tool_call(content)
                        if parsed:
                            call_counter += 1
                            messages.append({
                                "role": "assistant",
                                "tool_calls": [{
                                    "id": str(call_counter),
                                    "type": "function",
                                    "function": {
                                        "name": parsed["name"],
                                        "arguments": json.dumps(parsed["arguments"]),
                                    }
                                }]
                            })
                        else:
                            messages.append({"role": "assistant", "content": content})
                    else:
                        messages.append({"role": "assistant", "content": content})
                elif role == "tool":
                    has_tool_call = True
                    messages.append({
                        "role": "tool",
                        "tool_call_id": str(call_counter),
                        "content": content,
                    })

            if len(messages) < 3 or not has_tool_call:
                skipped += 1
                continue

            entry = {"messages": messages}
            if tools:
                entry["tools"] = tools

            converted.append(entry)

        except Exception as e:
            skipped += 1
            if skipped <= 5:
                print(f"  Warning: skipped example {i}: {e}")

    print(f"  Converted: {len(converted)}, Skipped: {skipped}")
    return converted


def _extract_tools_from_system(text: str) -> list[dict]:
    """Try to extract JSON tool definitions from a system prompt."""
    tools = []

    # Look for JSON arrays of function definitions
    # Pattern: [...] containing function objects
    json_pattern = re.compile(r'\[[\s\S]*?\{[\s\S]*?"name"[\s\S]*?\}[\s\S]*?\]')
    matches = json_pattern.findall(text)

    for match in matches:
        try:
            parsed = json.loads(match)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict):
                        # Normalize to OpenAI format
                        if "name" in item and "parameters" in item:
                            tools.append({
                                "type": "function",
                                "function": {
                                    "name": item["name"],
                                    "description": item.get("description", ""),
                                    "parameters": item.get("parameters", {}),
                                }
                            })
                        elif "function" in item:
                            tools.append(item)
        except json.JSONDecodeError:
            continue

    return tools


def _clean_system_prompt(text: str) -> str:
    """Remove tool definition JSON from system prompt, keep the instruction text."""
    # Remove JSON arrays that look like tool definitions
    cleaned = re.sub(r'\[[\s\S]*?\{[\s\S]*?"name"[\s\S]*?"parameters"[\s\S]*?\}[\s\S]*?\]', '', text)
    # Remove "Available functions:" type headers
    cleaned = re.sub(r'(?:Available |You have access to the following )(?:functions|tools)[:\s]*', '', cleaned)
    cleaned = cleaned.strip()
    # If nothing meaningful left, return a generic prompt
    if len(cleaned) < 20:
        return ""
    return cleaned


def _parse_tool_call(content: str) -> dict | None:
    """Parse a tool call from various formats."""
    # Format: <tool_call>{"name": ..., "arguments": ...}</tool_call>
    match = re.search(r'<(?:tool_call|functioncall)>\s*(\{[\s\S]*?\})\s*</(?:tool_call|functioncall)>', content)
    if match:
        try:
            data = json.loads(match.group(1))
            name = data.get("name", data.get("function", ""))
            args = data.get("arguments", data.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            if name:
                return {"name": name, "arguments": args}
        except json.JSONDecodeError:
            pass

    # Format: {"name": "func", "arguments": {...}} (plain JSON)
    match = re.search(r'\{[^{}]*"name"\s*:\s*"([^"]+)"[^{}]*"arguments"\s*:\s*(\{[^{}]*\})', content)
    if match:
        try:
            name = match.group(1)
            args = json.loads(match.group(2))
            return {"name": name, "arguments": args}
        except json.JSONDecodeError:
            pass

    # Format: <functioncall> name="func" arguments='...'
    match = re.search(r'<functioncall>\s*name="([^"]+)"\s*arguments=\'(\{[^\']*\})\'', content)
    if match:
        try:
            name = match.group(1)
            args = json.loads(match.group(2))
            return {"name": name, "arguments": args}
        except json.JSONDecodeError:
            pass

    return None


def _extract_tool_result(content: str) -> str:
    """Extract tool result from various formats."""
    # <tool_response>...</tool_response>
    match = re.search(r'<(?:tool_response|function_response)>([\s\S]*?)</(?:tool_response|function_response)>', content)
    if match:
        return match.group(1).strip()
    return content.strip()


def _parse_glaive_chat(chat_text: str) -> list[tuple[str, str]]:
    """Parse Glaive chat format into (role, content) tuples."""
    turns = []
    # Common Glaive patterns
    # USER: ... ASSISTANT: ... FUNCTION RESPONSE: ...
    parts = re.split(r'(USER:|ASSISTANT:|FUNCTION RESPONSE:|TOOL RESPONSE:)', chat_text)

    current_role = None
    for part in parts:
        part = part.strip()
        if part in ("USER:",):
            current_role = "user"
        elif part in ("ASSISTANT:",):
            current_role = "assistant"
        elif part in ("FUNCTION RESPONSE:", "TOOL RESPONSE:"):
            current_role = "tool"
        elif current_role and part:
            turns.append((current_role, part))

    return turns


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Hermes LoRA — Public Dataset Preparation")
    print("=" * 60)

    # Download and convert both datasets
    hermes_data = convert_hermes_fc(max_examples=11000)
    glaive_data = convert_glaive_fc(max_examples=5000)

    # Write combined output
    output_file = OUTPUT_DIR / "public_datasets.jsonl"
    total = 0
    with open(output_file, "w") as f:
        for example in hermes_data:
            f.write(json.dumps(example) + "\n")
            total += 1
        for example in glaive_data:
            f.write(json.dumps(example) + "\n")
            total += 1

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Hermes FC:  {len(hermes_data)} examples")
    print(f"Glaive FC:  {len(glaive_data)} examples")
    print(f"Total:      {total} examples")
    print(f"Output:     {output_file}")
    print(f"File size:  {output_file.stat().st_size / (1024*1024):.1f} MB")


if __name__ == "__main__":
    main()
