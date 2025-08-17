from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import numpy as np

def load_data(test_size: float = 0.2, random_state: int = 42):
    iris = load_iris(as_frame=True)
    X = iris.data.values.astype(np.float32)
    y = iris.target.values.astype(np.int64)
    return train_test_split(X, y, test_size=test_size, random_state=random_state)