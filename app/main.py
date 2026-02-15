import argparse
import json
import os
import sys
import subprocess

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", required=True)
    args = parser.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    messages = [{"role": "user", "content": args.p}]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read and return content of a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                    },
                    "required": ["file_path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Write",
                "description": "Write content to a file",
                "parameters": {
                    "type": "object",
                    "required": ["file_path", "content"],
                    "properties": {
                        "file_path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Bash",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": {"type": "string"},
                    },
                },
            },
        },
    ]

    print("Logs from your program will appear here!", file=sys.stderr)

    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=tools,
        )

        if not chat.choices:
            raise RuntimeError("No choices in response")

        message = chat.choices[0].message

        # Convert message to dict
        message_dict = {
            "role": message.role,
            "content": message.content,
        }

        if hasattr(message, "tool_calls") and message.tool_calls:
            message_dict["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message.tool_calls
            ]

        messages.append(message_dict)

        # Handle tool calls
        if hasattr(message, "tool_calls") and message.tool_calls:
            for tool_call in message.tool_calls:
                function_name = tool_call.function.name
                arguments = json.loads(tool_call.function.arguments)

                # READ
                if function_name == "Read":
                    file_path = arguments["file_path"]
                    try:
                        with open(file_path, "r") as f:
                            result = f.read()
                    except Exception as e:
                        result = f"Error reading file: {str(e)}"

                # WRITE
                elif function_name == "Write":
                    file_path = arguments["file_path"]
                    content = arguments["content"]

                    try:
                        dir_name = os.path.dirname(file_path)
                        if dir_name:
                            os.makedirs(dir_name, exist_ok=True)

                        with open(file_path, "w") as f:
                            f.write(content)

                        result = "File written successfully"
                    except Exception as e:
                        result = f"Error writing file: {str(e)}"

                # BASH
                elif function_name == "Bash":
                    command = arguments["command"]

                    try:
                        process = subprocess.run(
                            command,
                            shell=True,
                            capture_output=True,
                            text=True,
                        )

                        stdout = process.stdout
                        stderr = process.stderr

                        result = stdout + stderr

                    except Exception as e:
                        result = f"Error executing command: {str(e)}"

                else:
                    result = f"Unknown tool: {function_name}"

                # Append tool result
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

        else:
            if message.content:
                print(message.content)
            break


if __name__ == "__main__":
    main()
