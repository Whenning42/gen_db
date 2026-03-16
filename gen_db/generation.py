import abc

import numpy as np
import pandas as pd


class Distribution(abc.ABC):
    def __init__(self): ...

    def sample(self, n: int) -> np.ndarray: ...


class Gen:
    def __init__(self, hidden_fields=None, **kwargs):
        self.distributions: dict[str, Distribution] = kwargs
        self.hidden_fields: set[str] = set(hidden_fields or [])

    def generate(self, n: int) -> pd.DataFrame:
        sampled = {}
        for k, v in self.distributions.items():
            sampled[k] = v.sample(n)
        if "id" not in self.distributions:
            sampled["id"] = np.random.permutation(np.arange(n))

        df = pd.DataFrame(sampled)
        df.attrs["hidden_fields"] = self.hidden_fields
        return df
