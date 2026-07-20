import json
import os
import urllib.request
import tiktoken

# 1. SETUP API CREDENTIALS AND PAYLOAD
API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-api-key-here")
MODEL = "gpt-4o-mini"
ENDPOINT = "https://api.openai.com/v1/chat/completions"

system_prompt = "You are a concise assistant. Keep responses under 20 words."
user_prompt = "Explain what a token is in Large Language Models."

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt},
]

payload = {
    "model": MODEL,
    "messages": messages,
    "temperature": 0.3,
}

# 2. MAKE RAW HTTP REQUEST (No OpenAI SDK, just urllib)
headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {API_KEY}",
}

data = json.dumps(payload).encode("utf-8")
req = urllib.request.Request(ENDPOINT, data=data, headers=headers, method="POST")

print("--- SENDING RAW HTTP REQUEST ---")
try:
    with urllib.request.urlopen(req) as response:
        raw_response_bytes = response.read()
        raw_json = json.loads(raw_response_bytes.decode("utf-8"))
except Exception as e:
    print(f"HTTP Request Failed: {e}")
    exit(1)

# 3. PRINT UNFILTERED RAW JSON RESPONSE
print("\n--- RAW JSON RESPONSE FROM API ---")
print(json.dumps(raw_json, indent=2))

# 4. EXTRACT API RESPONSE AND TOKENS
output_text = raw_json["choices"][0]["message"]["content"]
api_prompt_tokens = raw_json["usage"]["prompt_tokens"]
api_completion_tokens = raw_json["usage"]["completion_tokens"]
api_total_tokens = raw_json["usage"]["total_tokens"]

# 5. MANUAL TOKEN COUNTING USING TIKTOKEN
# Load the BPE encoding matching gpt-4o models (o200k_base)
enc = tiktoken.encoding_for_model(MODEL)

# Manual Output Token Count: Just tokenize the raw string
manual_output_tokens = len(enc.encode(output_text))

# Manual Input Token Count:
# ChatML models format messages with framing tokens under the hood.
# Structure per message: <|im_start|>role\ncontent<|im_end|>
# Plus ~3 tokens for structural/priming overhead.
manual_input_tokens = 0
for msg in messages:
    manual_input_tokens += 4  # Overhead per message (im_start, role, newline, im_end)
    manual_input_tokens += len(enc.encode(msg["role"]))
    manual_input_tokens += len(enc.encode(msg["content"]))

manual_input_tokens += 2  # Primer tokens for assistant response

# 6. COMPARISON REPORT
print("\n--- TOKEN COUNT COMPARISON ---")
print(f"Generated Output Text: \"{output_text}\"\n")

print(f"{'Metric':<20} | {'API Reported':<12} | {'Manual Count':<12} | {'Match?':<6}")
print("-" * 60)
print(f"{'Prompt Tokens':<20} | {api_prompt_tokens:<12} | {manual_input_tokens:<12} | {api_prompt_tokens == manual_input_tokens}")
print(f"{'Completion Tokens':<20} | {api_completion_tokens:<12} | {manual_output_tokens:<12} | {api_completion_tokens == manual_output_tokens}")
print(f"{'Total Tokens':<20} | {api_total_tokens:<12} | {manual_input_tokens + manual_output_tokens:<12} | {api_total_tokens == (manual_input_tokens + manual_output_tokens)}")