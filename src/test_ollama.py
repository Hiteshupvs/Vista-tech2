import requests
url = "http://localhost:11434/api/chat"
payload = {
    "model": "llama3.2:3b",
    "messages": [{
            "role": "user",
            "content": "Explain Kubernetes Pods in two simple sentences."}],
    "stream": False}
response = requests.post(url, json=payload, timeout=120)
if response.status_code == 200:
    result = response.json()
    print("\n===== OLLAMA RESPONSE =====")
    print(result["message"]["content"])
    print("\nOllama connection successful!")
else:
    print("Error:", response.status_code)
    print(response.text)