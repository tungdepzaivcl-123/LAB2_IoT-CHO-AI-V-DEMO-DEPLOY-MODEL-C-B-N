import requests
import json

url = "http://127.0.0.1:8000/predict"
payload = {
    "room_id": "room_101",
    "device_id": "env_node_01",
    "timestamp": "2015-02-06 06:32:00",
    "Temperature": 21.93,
    "Humidity": 28.786,
    "Light": 469.53,
    "CO2": 834.85,
    "HumidityRatio": 0.001824
}

try:
    response = requests.post(url, json=payload)
    print("Status code:", response.status_code)
    print("Response:")
    print(json.dumps(response.json(), indent=2, ensure_ascii=False))
    if response.status_code == 200:
        print("\n✅ API TEST PASSED: FastAPI model deployment is working.")
    else:
        print("\n❌ API TEST FAILED")
except Exception as e:
    print("Error:", e)