import argparse
import json
import os
import sys

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

def execute_tool(tool_call):
    """Executes a single tool call and returns the result as a tool message."""
    function_name = tool_call.function.name
    arguments = json.loads(tool_call.function.arguments)

    if function_name == "Read":
        file_path = arguments["file_path"]
        try:
            with open(file_path, "r") as f:
                file_contents = f.read()
        except Exception as e:
            file_contents = f"Error reading file {file_path}: {str(e)}"

        # Return a message in the format expected by the loop
        return {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": file_contents,
        }
    else:
        # Unknown tool
        return {
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": f"Tool {function_name} not implemented",
        }


def main():
    # Parse command-line arguments
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    # Send prompt to the model
    chat = client.chat.completions.create(
        model="anthropic/claude-haiku-4.5",
        messages=[{"role": "user", "content": args.p}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "description": "Read and return content of a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "file_path": {
                                "type": "string",
                                "description": "The path to the file to read",
                            }
                        },
                        "required": ["file_path"],
                    },
                },
            }
        ],
    )

    if not chat.choices or len(chat.choices) == 0:
        raise RuntimeError("No choices in response")

    # Get the first choice
    message = chat.choices[0].message

    # Debug logs
    print("Logs from your program will appear here!", file=sys.stderr)

    # Check if there are any tool calls
    if hasattr(message, "tool_calls") and message.tool_calls and len(message.tool_calls) > 0:
        # Take the first tool call
        tool_call = message.tool_calls[0]

        function_name = tool_call.function.name
        arguments_json = tool_call.function.arguments
        arguments = json.loads(arguments_json)

        # Execute Read tool
        if function_name == "Read":
            file_path = arguments["file_path"]
            with open(file_path, "r") as f:
                file_contents = f.read()
            # Output file contents to stdout
            print(file_contents, end="")
    else:
        # If no tool call, print regular content
        print(message.content)


if __name__ == "__main__":
    main()
