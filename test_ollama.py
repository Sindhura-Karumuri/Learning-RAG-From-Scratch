
import requests

url = "http://localhost:11434/api/generate"

payload = {
    "model": "llama3.2:3b",
    "prompt": "Explain machine learning in simple words.",
    "stream": False
}

response = requests.post(
    url,
    json=payload,
    timeout=180
)

response.raise_for_status()

result = response.json()

print("LLM Response:")
print(result["response"])
