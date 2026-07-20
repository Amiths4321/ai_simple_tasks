import json
import os
import urllib.request
import urllib.error

def send_chat_request(messages):
    base_url = os.getenv("REMOTE_LLM_URL", "http://10.22.39.192:11434/api/chat")
    model = os.getenv("REMOTE_LLM_MODEL", "qwen2.5vl:latest")

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
    }

    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as e:
        print("Could not reach LLM server")
        print("URL:", base_url)
        print("Reason:", e.reason)
        raise

if __name__ == "__main__":
    messages = [{"role": "user", "content": "Say hello in one sentence."}]
    result = send_chat_request(messages)
    print(result["message"]["content"])