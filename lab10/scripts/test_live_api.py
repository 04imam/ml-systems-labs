import requests
import json
from torchvision import datasets, transforms

BASE_URL = "http://127.0.0.1:8000"

dataset = datasets.FashionMNIST(
    root="../lab09/data",
    train=False,
    download=False,
    transform=transforms.ToTensor()
)

image, label = dataset[0]

payload = {
    "image": image.squeeze(0).tolist()
}

response = requests.post(
    BASE_URL + "/predict",
    json=payload,
    timeout=30
)

print("VALID IMAGE TEST")
print("HTTP status:", response.status_code)
print("Actual class:", dataset.classes[label])
print(json.dumps(response.json(), indent=4))

response.raise_for_status()

print("\nINVALID SHAPE TEST")

response = requests.post(
    BASE_URL + "/predict",
    json={"image": [[0.5, 0.5]]},
    timeout=30
)

print("HTTP status:", response.status_code)
print(response.json())

assert response.status_code == 400

print("\nINVALID PIXEL RANGE TEST")

response = requests.post(
    BASE_URL + "/predict",
    json={"image": [[2.0] * 28 for _ in range(28)]},
    timeout=30
)

print("HTTP status:", response.status_code)
print(response.json())

assert response.status_code == 400

print("\nAll API smoke tests passed successfully")
