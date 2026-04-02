#!/usr/bin/env python3
"""Hermes Tool Execution Server — executes macOS automation commands for Hermes Chat.
Runs on port 9999 and accepts POST /execute with tool call payloads."""

import http.server
import json
import subprocess
import os
import time
import re
import signal
from urllib.parse import urlparse

PORT = 9999
HOME = os.path.expanduser("~")
MODELS_DIR = os.path.join(HOME, "Library", "Application Support", "Hermes", "models")
TRACES_DIR = os.path.join(HOME, "Library", "Application Support", "Hermes", "traces")
LLAMA_SERVER = "/opt/homebrew/bin/llama-server"
LLAMA_PORT = 8899

# Model management state
_llama_proc = None
_current_model = None

# Model catalog — maps friendly names to GGUF filenames and RAM usage
MODEL_CATALOG = {
    "qwen3-8b":    {"file": "qwen3-8b.gguf",    "ram_gb": 5.2},
    "qwen3-14b":   {"file": "qwen3-14b.gguf",   "ram_gb": 9.3},
    "qwen3-30b":   {"file": "qwen3-30b.gguf",   "ram_gb": 18.0},
}

def model_load(model_name):
    """Start llama-server with the specified model. Kills any existing instance."""
    global _llama_proc, _current_model

    if model_name not in MODEL_CATALOG:
        return {"error": f"Unknown model: {model_name}. Available: {list(MODEL_CATALOG.keys())}"}

    info = MODEL_CATALOG[model_name]
    gguf_path = os.path.join(MODELS_DIR, info["file"])
    if not os.path.exists(gguf_path):
        return {"error": f"Model file not found: {gguf_path}"}

    # If same model already loaded, just return
    if _current_model == model_name and _llama_proc and _llama_proc.poll() is None:
        return {"status": "already_loaded", "model": model_name, "port": LLAMA_PORT}

    # Kill existing
    model_unload()

    print(f"  MODEL: Loading {model_name} ({info['ram_gb']} GB)...")
    _llama_proc = subprocess.Popen(
        [LLAMA_SERVER,
         "--model", gguf_path,
         "--port", str(LLAMA_PORT),
         "--host", "0.0.0.0",
         "--n-gpu-layers", "99",
         "--ctx-size", "8192",
         "--log-disable"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Wait for health check (large models can take 60s+ to load)
    for i in range(90):
        try:
            import urllib.request
            resp = urllib.request.urlopen(f"http://localhost:{LLAMA_PORT}/health", timeout=1)
            data = json.loads(resp.read())
            if data.get("status") == "ok":
                _current_model = model_name
                print(f"  MODEL: {model_name} ready on port {LLAMA_PORT} ({i+1}s)")
                return {"status": "loaded", "model": model_name, "port": LLAMA_PORT, "ram_gb": info["ram_gb"]}
        except:
            pass
        time.sleep(1)

    # Timeout — kill the process
    model_unload()
    return {"error": f"Failed to start {model_name} within 90s"}

def model_unload():
    """Kill the current llama-server process."""
    global _llama_proc, _current_model
    if _llama_proc and _llama_proc.poll() is None:
        print(f"  MODEL: Unloading {_current_model}")
        _llama_proc.terminate()
        try:
            _llama_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _llama_proc.kill()
    _llama_proc = None
    _current_model = None
    return {"status": "unloaded"}

def model_status():
    """Return current model status."""
    if _llama_proc and _llama_proc.poll() is None and _current_model:
        info = MODEL_CATALOG.get(_current_model, {})
        return {"status": "loaded", "model": _current_model, "port": LLAMA_PORT, "ram_gb": info.get("ram_gb", 0)}
    return {"status": "unloaded", "model": None}

def run_cmd(cmd, timeout=30):
    """Run a shell command and return stdout/stderr."""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=HOME)
        output = result.stdout.strip()
        if result.returncode != 0 and result.stderr:
            output += f"\nSTDERR: {result.stderr.strip()}"
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return "ERROR: Command timed out after 30s"
    except Exception as e:
        return f"ERROR: {e}"

def run_applescript(script):
    """Run an AppleScript and return result."""
    return run_cmd(f"osascript -e '{script}'")

def execute_tool(name, args):
    """Execute a tool by name with given arguments. Returns result string."""

    if name == "open_application":
        app = args.get("name", "")
        result = run_cmd(f'open -a "{app}"')
        time.sleep(1)
        return f"Opened {app}. {result}"

    elif name == "click_element":
        # Accept coordinates or description
        x = args.get("x")
        y = args.get("y")
        desc = args.get("description", "")
        if x and y:
            run_cmd(f"/opt/homebrew/bin/cliclick c:{x},{y}")
            return f"Clicked at ({x}, {y})"
        elif desc:
            return f"Cannot click by description without screen analysis. Provide x,y coordinates. Use read_screen first to identify element positions."
        return "ERROR: Provide x,y coordinates or description"

    elif name == "type_text":
        text = args.get("text", "")
        # Escape special chars for cliclick
        safe_text = text.replace('"', '\\"')
        run_cmd(f'/opt/homebrew/bin/cliclick t:"{safe_text}"')
        return f"Typed: {text[:100]}{'...' if len(text) > 100 else ''}"

    elif name == "press_key":
        key = args.get("key", "")
        modifiers = args.get("modifiers", [])
        # Map common shortcuts to cliclick format
        key_map = {
            "return": "return", "enter": "return", "tab": "tab",
            "escape": "esc", "esc": "esc", "space": "space",
            "delete": "delete", "backspace": "delete",
            "up": "arrow-up", "down": "arrow-down",
            "left": "arrow-left", "right": "arrow-right",
        }
        cliclick_key = key_map.get(key.lower(), key.lower())

        cmd_parts = []
        for mod in modifiers:
            mod_lower = mod.lower()
            if mod_lower in ("cmd", "command"): cmd_parts.append("kd:cmd")
            elif mod_lower in ("shift",): cmd_parts.append("kd:shift")
            elif mod_lower in ("alt", "option"): cmd_parts.append("kd:alt")
            elif mod_lower in ("ctrl", "control"): cmd_parts.append("kd:ctrl")

        cmd_parts.append(f"kp:{cliclick_key}")

        for mod in reversed(modifiers):
            mod_lower = mod.lower()
            if mod_lower in ("cmd", "command"): cmd_parts.append("ku:cmd")
            elif mod_lower in ("shift",): cmd_parts.append("ku:shift")
            elif mod_lower in ("alt", "option"): cmd_parts.append("ku:alt")
            elif mod_lower in ("ctrl", "control"): cmd_parts.append("ku:ctrl")

        run_cmd(f"/opt/homebrew/bin/cliclick {' '.join(cmd_parts)}")
        mod_str = "+".join(modifiers) + "+" if modifiers else ""
        return f"Pressed {mod_str}{key}"

    elif name == "read_screen":
        screenshot_path = "/tmp/hermes-screen-read.png"
        run_cmd(f"screencapture {screenshot_path}")
        # Get frontmost app and window info
        front_app = run_applescript(
            'tell application "System Events" to get name of first application process whose frontmost is true'
        )
        window_title = run_applescript(
            'tell application "System Events" to get title of front window of first application process whose frontmost is true'
        )
        return f"Screenshot saved to {screenshot_path}. Frontmost app: {front_app}, Window: {window_title}"

    elif name == "scroll":
        direction = args.get("direction", "down")
        amount = args.get("amount", 5)
        scroll_val = -amount if direction == "down" else amount
        # Use AppleScript for scrolling
        run_cmd(f'/opt/homebrew/bin/cliclick "kd:fn" "kp:{"arrow-down" if direction == "down" else "arrow-up"}" "ku:fn"')
        return f"Scrolled {direction} by {amount}"

    elif name == "select_menu":
        app = args.get("app", "")
        menu = args.get("menu", "")
        item = args.get("item", "")
        script = f'tell application "{app}" to activate\n'
        script += f'tell application "System Events" to tell process "{app}" to click menu item "{item}" of menu "{menu}" of menu bar 1'
        result = run_applescript(script.replace("'", "'\\''"))
        return f"Selected menu: {app} > {menu} > {item}. {result}"

    elif name == "drag_drop":
        from_x = args.get("from_x", 0)
        from_y = args.get("from_y", 0)
        to_x = args.get("to_x", 0)
        to_y = args.get("to_y", 0)
        run_cmd(f"/opt/homebrew/bin/cliclick dd:{from_x},{from_y} du:{to_x},{to_y}")
        return f"Dragged from ({from_x},{from_y}) to ({to_x},{to_y})"

    elif name == "find_element":
        text = args.get("text", "")
        # Use AppleScript to search UI elements
        script = f'''tell application "System Events"
    tell process (name of first application process whose frontmost is true)
        set allElements to every UI element of front window
        set found to {{}}
        repeat with elem in allElements
            try
                if description of elem contains "{text}" or value of elem contains "{text}" or title of elem contains "{text}" then
                    set end of found to (name of elem & " at " & (position of elem as text))
                end if
            end try
        end repeat
        return found as text
    end tell
end tell'''
        result = run_applescript(script.replace("'", "'\\''"))
        return f"Search for '{text}': {result}" if result else f"No elements found matching '{text}'"

    elif name == "switch_window":
        app = args.get("app", "")
        if app:
            run_cmd(f'open -a "{app}"')
            time.sleep(0.5)
            return f"Switched to {app}"
        else:
            # Cmd+Tab
            run_cmd("/opt/homebrew/bin/cliclick kd:cmd kp:tab ku:cmd")
            return "Switched to previous window (Cmd+Tab)"

    elif name == "file_operation":
        op = args.get("operation", "")
        path = args.get("path", "").replace("~", HOME)
        dest = args.get("destination", "").replace("~", HOME) if args.get("destination") else ""

        # Resolve relative paths to home directory
        for var_name in ['path', 'dest']:
            val = locals()[var_name]
            if val and not val.startswith("/"):
                val = os.path.join(HOME, val)
                locals()[var_name] = val
        path = path if path.startswith("/") else os.path.join(HOME, path)
        dest = dest if not dest or dest.startswith("/") else os.path.join(HOME, dest)

        # Security: only allow operations within home directory
        for p in [path, dest]:
            if p and not p.startswith(HOME) and not p.startswith("/tmp"):
                return f"ERROR: Operations restricted to home directory. Path: {p}"

        if op == "create_folder" or op == "mkdir":
            run_cmd(f'mkdir -p "{path}"')
            return f"Created folder: {path}"
        elif op == "move" or op == "mv":
            run_cmd(f'mv "{path}" "{dest}"')
            return f"Moved {path} to {dest}"
        elif op == "copy" or op == "cp":
            run_cmd(f'cp -r "{path}" "{dest}"')
            return f"Copied {path} to {dest}"
        elif op == "delete" or op == "rm":
            # Safety: move to trash instead of rm
            run_cmd(f'mv "{path}" ~/.Trash/')
            return f"Moved to Trash: {path}"
        elif op == "list" or op == "ls":
            result = run_cmd(f'ls -la "{path}"')
            return result
        elif op == "read":
            result = run_cmd(f'cat "{path}" | head -50')
            return result
        elif op == "write":
            content = args.get("content", "")
            with open(path, "w") as f:
                f.write(content)
            return f"Wrote {len(content)} chars to {path}"
        elif op == "append":
            content = args.get("content", "")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a") as f:
                f.write(content)
            return f"Appended {len(content)} chars to {path}"
        elif op == "rename":
            new_name = args.get("new_name", "")
            dir_path = os.path.dirname(path)
            new_path = os.path.join(dir_path, new_name)
            run_cmd(f'mv "{path}" "{new_path}"')
            return f"Renamed to {new_path}"
        else:
            return f"Unknown file operation: {op}. Use: create_folder, move, copy, delete, list, read, write, rename"

    elif name == "run_command":
        command = args.get("command", "")
        background = args.get("background", False)
        # Security: block dangerous commands
        dangerous = ["rm -rf /", "mkfs", "dd if=", ":(){", "fork bomb"]
        if any(d in command.lower() for d in dangerous):
            return "ERROR: Command blocked for safety"
        # Detect server/daemon-like commands and run in background
        server_patterns = ["serve", "server", "start", "run", "listen"]
        if background or any(p in command.lower() for p in server_patterns):
            try:
                subprocess.Popen(command, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(1)
                return f"Started in background: {command}"
            except Exception as e:
                return f"ERROR: {e}"
        result = run_cmd(command)
        return result

    elif name == "web_navigate":
        url = args.get("url", "")
        if not url.startswith("http"):
            url = "https://" + url
        run_cmd(f'open "{url}"')
        return f"Opened {url} in default browser"

    elif name == "wait":
        seconds = min(args.get("seconds", 1), 10)  # Cap at 10s
        time.sleep(seconds)
        return f"Waited {seconds} seconds"

    else:
        return f"Unknown tool: {name}. Available: open_application, click_element, type_text, press_key, read_screen, scroll, select_menu, drag_drop, find_element, switch_window, file_operation, run_command, web_navigate, wait"


class ToolHandler(http.server.BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        """Handle CORS preflight."""
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _json_response(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_GET(self):
        if self.path == "/health":
            self._json_response({"status": "ok"})
        elif self.path == "/model/status":
            self._json_response(model_status())
        elif self.path == "/model/catalog":
            self._json_response({"models": MODEL_CATALOG, "port": LLAMA_PORT})
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length)) if length > 0 else {}

        if self.path == "/execute":
            tool_name = body.get("name", "")
            tool_args = body.get("arguments", {})

            print(f"  EXEC: {tool_name}({json.dumps(tool_args)[:100]})")
            result = execute_tool(tool_name, tool_args)
            print(f"  RESULT: {result[:100]}")
            self._json_response({"result": result})

        elif self.path == "/model/load":
            model_name = body.get("model", "")
            result = model_load(model_name)
            self._json_response(result)

        elif self.path == "/model/unload":
            result = model_unload()
            self._json_response(result)

        elif self.path == "/health":
            self._json_response({"status": "ok"})
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        """Suppress default logging, we do our own."""
        pass


if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(TRACES_DIR, exist_ok=True)

    # Clean up llama-server on exit
    def _cleanup(sig=None, frame=None):
        model_unload()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, _cleanup)
    signal.signal(signal.SIGINT, _cleanup)

    print(f"Hermes Tool Server starting on http://localhost:{PORT}")
    print(f"Models dir: {MODELS_DIR}")
    print(f"LLM server port: {LLAMA_PORT}")
    avail = [f for f in os.listdir(MODELS_DIR) if f.endswith('.gguf')]
    print(f"Available models: {avail}")
    print("Ready.\n")

    with http.server.HTTPServer(("", PORT), ToolHandler) as httpd:
        httpd.serve_forever()
