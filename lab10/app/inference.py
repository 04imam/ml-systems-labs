from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "teacher_fp32.onnx"

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


class InferenceEngine:

    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(MODEL_PATH),
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict(self, tensor):
        logits = self.session.run(
            [self.output_name],
            {self.input_name: tensor}
        )[0][0]

        exp = np.exp(logits - np.max(logits))
        probabilities = exp / exp.sum()

        prediction = int(np.argmax(probabilities))

        return {
            "prediction": prediction,
            "class_name": CLASS_NAMES[prediction],
            "confidence": float(probabilities[prediction]),
            "probabilities": probabilities.tolist()
        }
