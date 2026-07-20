import json
import sys
import urllib.request

SERVER_IP = "10.22.39.192"
PORT = "11434"
ENDPOINT = f"http://{SERVER_IP}:{PORT}/api/chat"
MODEL_NAME = "qwen2.5vl:latest"

def main():
    print("=" * 60)
    print("  TERMINAL STREAMING CHATBOT (Multi-Turn Memory)")
    print("  Type 'exit' or 'quit' to end the chat.")
    print("  Type 'clear' to reset conversation history.")
    print("=" * 60)

    # Memory at this stage is literally just an in-memory list of messages.
    # Every API call sends the ENTIRE message array back to the model.
    messages = [
        {"role": "system", "content": "You are a concise, helpful IT peer and developer assistant."}
    ]

    while True:
        try:
            user_input = input("\nYou > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting chat.")
            break

        if not user_input:
            continue

        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if user_input.lower() == "clear":
            messages = [messages[0]]  # Retain only the system prompt
            print("--- Memory cleared ---")
            continue

        # 1. Append the new user turn to history
        messages.append({"role": "user", "content": user_input})

        # 2. Build HTTP request with full history and stream=True
        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": 0.7
            }
        }

        headers = {"Content-Type": "application/json"}
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(ENDPOINT, data=data, headers=headers, method="POST")

        print("Assistant > ", end="", flush=True)

        assistant_response = ""

        try:
            with urllib.request.urlopen(req) as response:
                for line in response:
                    if not line:
                        continue
                    
                    chunk_json = json.loads(line.decode("utf-8"))
                    
                    # Extract incremental token piece
                    content_piece = chunk_json.get("message", {}).get("content", "")
                    assistant_response += content_piece
                    
                    # Stream directly to stdout (flush=True forces instant rendering)
                    sys.stdout.write(content_piece)
                    sys.stdout.flush()

            # 3. Append assistant response to memory so the next turn remembers it
            messages.append({"role": "assistant", "content": assistant_response})
            print() # New line after generation completes

        except Exception as e:
            print(f"\n[Error streaming response: {e}]")
            # Pop the unfulfilled user message if request failed
            messages.pop()

if __name__ == "__main__":
    main()