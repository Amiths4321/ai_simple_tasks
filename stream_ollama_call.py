import json
import time
import urllib.request

SERVER_IP = "10.22.39.192"
PORT = "11434"
ENDPOINT = f"http://{SERVER_IP}:{PORT}/api/chat"
MODEL_NAME = "qwen2.5vl:latest"

payload = {
    "model": MODEL_NAME,
    "messages": [
        {"role": "system", "content": "You are a helpful IT peer."},
        {"role": "user", "content": "Write a short 3-sentence summary of why multi-agent systems are useful."}
    ],
    "stream": True  # Enable HTTP chunked streaming
}

headers = {"Content-Type": "application/json"}
data = json.dumps(payload).encode("utf-8")
req = urllib.request.Request(ENDPOINT, data=data, headers=headers, method="POST")

print(f"--- STREAMING FROM REMOTE SERVER ({ENDPOINT}) ---\n")

start_time = time.time()
first_token_time = None
chunk_count = 0
full_response = ""

# Open the HTTP connection and stream lines as they arrive from the GPU server
try:
    with urllib.request.urlopen(req) as response:
        for line in response:
            if not line:
                continue
            
            # Record Time To First Token (TTFT)
            if first_token_time is None:
                first_token_time = time.time() - start_time
            
            chunk_count += 1
            chunk_json = json.loads(line.decode("utf-8"))
            
            # Extract incremental text content
            content_piece = chunk_json.get("message", {}).get("content", "")
            full_response += content_piece
            
            # Print token-by-token directly to stdout (flush=True forces instant rendering)
            print(content_piece, end="", flush=True)
            
            # Final chunk contains evaluation summary metrics
            if chunk_json.get("done", False):
                total_tokens = chunk_json.get("eval_count", 0)
                eval_duration_ns = chunk_json.get("eval_duration", 1)
                tps = total_tokens / (eval_duration_ns / 1e9)

except Exception as e:
    print(f"\nStreaming Error: {e}")
    exit(1)

print("\n\n--- STREAMING METRICS ---")
print(f"Time to First Token (TTFT): {first_token_time:.3f} seconds")
print(f"HTTP Chunks Received: {chunk_count}")
print(f"Total Output Tokens: {total_tokens}")
print(f"Generation Speed: {tps:.2f} tokens/sec")