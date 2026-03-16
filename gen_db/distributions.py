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
        self.weights = np.asarray(weights, dtype=float)
        self.weights /= np.sum(self.weights)

    def sample(self, n: int):
        return np.random.choice(self.vals, size=n, p=self.weights)


class Map(Distribution):
    def __init__(self, fn, *args):
        self.fn = fn
        self.args = args

    def sample(self, n: int):
        return self.fn(*[val.sample(n) for val in self.args])


class SampleList(Distribution):
    """Sample a variable-length subset per row. Returns an array of lists."""

    def __init__(self, vals, min_count, max_count):
        self.vals = np.array(vals)
        self.min_count = min_count
        self.max_count = max_count

    def sample(self, n: int):
        counts = np.random.randint(self.min_count, self.max_count + 1, size=n)
        result = np.empty(n, dtype=object)
        for i in range(n):
            result[i] = list(np.random.choice(self.vals, size=counts[i], replace=False))
        return result


class CategoryDist(Distribution):
    """Sample a normalized weight vector over num_categories for each row."""

    def __init__(self, num_categories, exp=2):
        self.num_categories = num_categories
        self.exp = exp

    def sample(self, n: int):
        raw = np.random.power(self.exp, size=(n, self.num_categories))
        normed = raw / raw.sum(axis=1, keepdims=True)
        result = np.empty(n, dtype=object)
        for i in range(n):
            result[i] = normed[i]
        return result
