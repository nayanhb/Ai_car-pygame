from random import randint, sample
from sensor import Sensor
from box import Box
from neural_natwork import AI, rng, np


class Pop:
    def __init__(self, num: int, WIDTH, HEIGHT, best):
        """num = no. of ais"""
        self.w, self.h = WIDTH, HEIGHT
        self.pop = []
        for _ in range(num ):
            _T1 = Box(WIDTH // 2, HEIGHT - 200, 100)
            _T2 = Sensor(_T1)
            self.pop.append(
                {"car": _T1, "sens": _T2, "ai": AI(_T1, _T2), "crashed": False}
            )
        if best:
            self.pop[-1]["ai"].load()

    def cal_fitness(self, distance: float):
        for i in self.pop:
            if not i["crashed"]:
                i["ai"].fitness = distance

    def best(self) -> AI|None:
        top = -1
        sel = None
        for i in self.pop:
            if i["ai"].fitness >= top:
                top = i["ai"].fitness
                sel: AI = i["ai"]
        return sel

    def selection(self):
        selected = [None, None]
        t1 = t2 = -1
        for i in self.pop:
            if i["ai"].fitness >= t1:
                t2 = t1
                t1 = i["ai"].fitness
                selected[1] = selected[0]
                selected[0] = i["ai"]

            elif i["ai"].fitness >= t2:
                selected[1] = i["ai"]

        return selected

    def mutate(self, child_wab, *selected: AI):
        num = len(self.pop)
        self.pop = []

        for _ in range(num - 1):
            _T1 = Box(self.w // 2, self.h - 200, 100)
            _T2 = Sensor(_T1)

            mutated_weights = [
                w + rng.uniform(-0.3, 0.3, w.shape) for w in child_wab[0]
            ]

            mutated_biases = [b + rng.uniform(-0.3, 0.3, b.shape) for b in child_wab[1]]

            self.pop.append(
                {
                    "car": _T1,
                    "sens": _T2,
                    "ai": AI(_T1, _T2, mutated_weights, mutated_biases),
                    "crashed": False,
                }
            )

        # Preserve one unmutated elite
        _T1 = Box(self.w // 2, self.h - 200, 100)
        _T2 = Sensor(_T1)

        self.pop.append(
            {
                "car": _T1,
                "sens": _T2,
                "ai": AI(
                    _T1,
                    _T2,
                    selected[0].weights.copy(),
                    selected[0].biases.copy(),
                ),
                "crashed": False,
            }
        )

    def crossover(self, *parents: AI):
        p1, p2 = parents
        child_w = []
        child_b = []

        for i in range(len(p1.weights)):
            mask = rng.random(p1.weights[i].shape) > 0.4
            child_w.append(np.where(mask, p1.weights[i], p2.weights[i]))

            mask = rng.random(p1.biases[i].shape) > 0.4
            child_b.append(np.where(mask, p1.biases[i], p2.biases[i]))

        return child_w, child_b

    def reproduce(self):
        selected = self.selection()
        child_wab = self.crossover(*selected)
        self.mutate(child_wab, *selected)
