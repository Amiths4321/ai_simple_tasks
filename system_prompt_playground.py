import json
import urllib.request

SERVER_IP = "10.22.39.192"
PORT = "11434"
ENDPOINT = f"http://{SERVER_IP}:{PORT}/api/chat"
MODEL_NAME = "qwen2.5vl:latest"

def query_llm(system_prompt: str, user_prompt: str) -> dict:
    """Sends a raw HTTP POST request to Ollama and returns the generated content & metrics."""
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {
            "temperature": 0.7  # Moderate creativity
        }
    }

    headers = {"Content-Type": "application/json"}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(ENDPOINT, data=data, headers=headers, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            res_json = json.loads(response.read().decode("utf-8"))
            return {
                "response": res_json["message"]["content"],
                "eval_count": res_json.get("eval_count", 0),
                "eval_duration_ms": res_json.get("eval_duration", 0) / 1e6,
            }
    except Exception as e:
        return {"error": str(e)}

def main():
    print("=" * 60)
    print("      SYSTEM PROMPT PLAYGROUND (Ollama Remote Server)")
    print("=" * 60)

    # 1. Take a fixed user prompt
    print("\n[Step 1] Enter the test User Prompt (or press Enter for default):")
    user_prompt = input("User > ").strip()
    if not user_prompt:
        user_prompt = "I accidentally deleted a production database table. What should I do?"

    print(f"\nLocked User Prompt: \"{user_prompt}\"\n")

    # 2. Pre-defined system prompt personas to compare
    system_prompts = [
        ("No System Prompt", ""),
        ("Panicked Junior Dev", "You are an anxious junior developer who freaks out over minor errors."),
        ("Strict Enterprise SRE", "You are a senior Site Reliability Engineer. Give concise, step-by-step incident response commands only."),
        ("Pirate Captain", "You are an 18th-century pirate captain who translates IT incidents into nautical crises."),
    ]

    # 3. Execute and compare
    for label, sys_prompt in system_prompts:
        print("=" * 60)
        print(f"SYSTEM PROMPT [{label}]:")
        print(f"\"{sys_prompt if sys_prompt else '[EMPTY]'}\"")
        print("-" * 60)

        result = query_llm(sys_prompt, user_prompt)

        if "error" in result:
            print(f"Error: {result['error']}\n")
            continue

        print(f"RESPONSE:\n{result['response']}\n")
        print(f"[Metrics: {result['eval_count']} tokens generated in {result['eval_duration_ms']:.1f}ms]")
        print("\n")

if __name__ == "__main__":
    main()