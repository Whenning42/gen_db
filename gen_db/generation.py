import abc

import numpy as np
import pandas as pd


class Distribution(abc.ABC):
    def __init__(self): ...

    def sample(self, n: int) -> np.ndarray: ...


class Gen:
    def __init__(self, **kwargs):
        self.distributions: dict[str, Distribution] = kwargs

    def generate(self, n: int) -> pd.DataFrame:
        sampled = {}
        for k, v in self.distributions.items():
            sampled[k] = v.sample(n)
        if "id" not in self.distributions:
            sampled["id"] = np.random.permutation(np.arange(n))

        return pd.DataFrame(sampled)
