import numpy as np
from src.config import COST_MATRIX

def argmax(p):
    return p.argmax(1)

def min_cost(p):
    return (p @ COST_MATRIX).argmin(1)

DECISIONS = {"argmax": argmax, "min_cost": min_cost}
