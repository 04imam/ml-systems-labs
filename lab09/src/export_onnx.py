import torch
from model import FashionCNN

torch.manual_seed(42)

model = FashionCNN()
model.load_state_dict(
    torch.load(
        "results/fashion_cnn.pth",
        map_location="cpu",
        weights_only=True
    )
)
model.eval()

dummy_input = torch.randn(1, 1, 28, 28)

torch.onnx.export(
    model,
    dummy_input,
    "results/fashion_cnn.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=17,
    dynamic_axes={
        "input": {0: "batch_size"},
        "output": {0: "batch_size"}
    }
)

print("ONNX export completed successfully")
print("File saved: results/fashion_cnn.onnx")
