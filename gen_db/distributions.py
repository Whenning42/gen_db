import numpy as np

from gen_db.generation import Distribution


class Uniform(Distribution):
    def __init__(self, vals):
        self.vals = vals

    def sample(self, n: int):
        return np.random.choice(self.vals, n)


class PowerLaw(Distribution):
    def __init__(self, exp, min, max):
        self.exp = -exp
        self.min = min
        self.max = max

    def sample(self, n: int):
        u = np.random.rand(n)
        return np.floor(
            (self.min**self.exp - u * (self.min**self.exp - self.max**self.exp))
            ** (1.0 / self.exp)
        )


class Sample(Distribution):
    def __init__(self, vals, weights=None):
        if not isinstance(vals, np.ndarray):
            vals = np.array(vals)
        if weights is not None and not isinstance(weights, np.ndarray):
            weights = np.array(weights)

        self.vals = vals
        self.weights = weights
        self.weights /= np.sum(self.weights)  # type: ignore

    def sample(self, n: int):
        return np.random.choice(self.vals, size=n, p=self.weights)


class Map(Distribution):
    def __init__(self, fn, *args):
        self.fn = fn
        self.args = args

    def sample(self, n: int):
        return self.fn(*[val.sample(n) for val in self.args])
