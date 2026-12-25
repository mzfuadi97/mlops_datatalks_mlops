import json
import sys

import requests

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:9696"

SAMPLE = {
    "energy_kcal_100g": 250.0,
    "fat_100g": 10.0,
    "saturated_fat_100g": 4.0,
    "carbohydrates_100g": 30.0,
    "sugars_100g": 12.0,
    "proteins_100g": 7.0,
    "fiber_100g": 2.0,
    "salt_100g": 0.8,
    "additives_n": 2,
    "main_category": "snacks",
}


def main():
    health = requests.get(f"{BASE_URL}/health", timeout=10)
    print("health:", health.status_code, health.json())

    response = requests.post(f"{BASE_URL}/predict", json=SAMPLE, timeout=10)
    print("predict status:", response.status_code)
    print("predict body:", json.dumps(response.json(), indent=2))
    response.raise_for_status()


if __name__ == "__main__":
    main()
