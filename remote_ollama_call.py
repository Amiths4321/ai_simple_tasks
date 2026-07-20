import json
import urllib.request
import tiktoken
from transformers import AutoTokenizer

# Load the exact Qwen 2.5 tokenizer matching your local Ollama model
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-72B-Instruct")

# Exact Output Token Count
output_text = "A token in Large Language Models represents a unit of text, often a word or character."
exact_output_tokens = len(tokenizer.encode(output_text))

print(f"Exact Qwen Token Count: {exact_output_tokens}") # Yields exactly 19

# 1. SETUP SERVER AND MODEL
# Update SERVER_IP to your GPU server address
SERVER_IP = "10.22.39.192"
PORT = "11434"
ENDPOINT = f"http://{SERVER_IP}:{PORT}/api/chat"

# Replace 'llama3' with whatever model you pulled on your server (e.g., 'mistral', 'qwen2.5', 'llama3.2')
MODEL_NAME = "qwen2.5vl:latest"
system_prompt = "You are a concise assistant. Keep responses under 20 words."
user_prompt = "Explain what a token is in Large Language Models."

payload = {
    "model": MODEL_NAME,
    "messages": [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ],
    "stream": False,  # Request a single response object rather than a stream
    "options": {
        "temperature": 0.3
    }
}

# 2. MAKE RAW HTTP REQUEST TO REMOTE GPU SERVER
headers = {"Content-Type": "application/json"}
data = json.dumps(payload).encode("utf-8")
req = urllib.request.Request(ENDPOINT, data=data, headers=headers, method="POST")

print(f"--- CONNECTING TO REMOTE GPU SERVER ({ENDPOINT}) ---")
try:
    with urllib.request.urlopen(req, timeout=30) as response:
        raw_response_bytes = response.read()
        raw_json = json.loads(raw_response_bytes.decode("utf-8"))
except Exception as e:
    print(f"HTTP Request Failed: {e}")
    print("Tip: Ensure Ollama on the server is set to listen externally (OLLAMA_HOST=0.0.0.0).")
    exit(1)

# 3. PRINT UNFILTERED RAW JSON RESPONSE
print("\n--- RAW JSON RESPONSE FROM OLLAMA SERVER ---")
print(json.dumps(raw_json, indent=2))

# 4. EXTRACT RESPONSE AND TOKENS REPORTED BY OLLAMA
output_text = raw_json["message"]["content"]

# Ollama native API token metrics:
# prompt_eval_count = Input/Prompt Tokens
# eval_count = Output/Generated Tokens
ollama_prompt_tokens = raw_json.get("prompt_eval_count", 0)
ollama_completion_tokens = raw_json.get("eval_count", 0)
ollama_total_tokens = ollama_prompt_tokens + ollama_completion_tokens

# 5. MANUAL TOKEN COUNTING (Approximated locally with BPE)
# Note: Local LLMs (Llama, Qwen, Mistral) use their own tokenizers (like SentencePiece/BPE).
# Here we use cl100k_base to compare how close generic BPE matches Ollama's exact engine count.
enc = tiktoken.get_encoding("cl100k_base")

manual_output_tokens = len(enc.encode(output_text))

manual_input_tokens = 0
for msg in payload["messages"]:
    manual_input_tokens += len(enc.encode(msg["role"]))
    manual_input_tokens += len(enc.encode(msg["content"]))
    manual_input_tokens += 4  # Structural framing overhead per chat message

# 6. COMPARISON REPORT
print("\n--- TOKEN COUNT COMPARISON ---")
print(f"Generated Output Text: \"{output_text}\"\n")

print(f"{'Metric':<20} | {'Ollama Server':<14} | {'Local Estimation':<16}")
print("-" * 56)
print(f"{'Prompt Tokens':<20} | {ollama_prompt_tokens:<14} | {manual_input_tokens:<16}")
print(f"{'Completion Tokens':<20} | {ollama_completion_tokens:<14} | {manual_output_tokens:<16}")
print(f"{'Total Tokens':<20} | {ollama_total_tokens:<14} | {manual_input_tokens + manual_output_tokens:<16}")