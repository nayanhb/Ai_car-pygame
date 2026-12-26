from obstacle import Obstacle
from box import Box
from sensor import Sensor, readings_to_input

import numpy as np

rng = np.random.default_rng()


class AI:
    def __init__(self, box: Box, sens: Sensor, weights=None, biases=None):
        self.box = box
        self.sens = sens

        input_size = sens.raycount
        if weights is None:
            self.weights = [
                rng.uniform(-1.0,1.0,(input_size, 5)),
                rng.uniform(-1.0, 1.0,(5, 5)),
                rng.uniform(-1.0, 1.0,(5, 3)),
            ]
        else:
            self.weights = weights

        if biases is None:
            self.biases = [rng.uniform(-1.0, 1.0,(1, 5)), rng.uniform(-1.0, 1.0,(1, 5)), rng.uniform(-1.0, 1.0,(1, 3))]
        else:
            self.biases = biases

        self.fitness = 0  # in the main file, it is put directly

    def Relu(self, inputs) -> np.array:
        return np.maximum(0, inputs)

    def feedforward(self):
        readings = self.sens.readings

        r_val = readings_to_input(readings)

        a = self.Relu(r_val @ self.weights[0] + self.biases[0])
        a = a @ self.weights[1] + self.biases[1]
        a = a @ self.weights[2] + self.biases[2]

        return np.argmax(a)

    def save(self, filename="brain.npz"):
        payload = {}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            payload[f"w_{i}"] = w
            payload[f"b_{i}"] = b
        np.savez(filename, **payload)

    def load(self, filename="brain.npz"):
        with np.load(filename) as data:
            weights = []
            biases = []
            i = 0
            while f"w_{i}" in data and f"b_{i}" in data:
                weights.append(data[f"w_{i}"])
                biases.append(data[f"b_{i}"])
                i += 1

        if not weights:
            raise ValueError(f"No valid weight/bias layers found in {filename!r}.")

        self.weights = weights
        self.biases = biases
        