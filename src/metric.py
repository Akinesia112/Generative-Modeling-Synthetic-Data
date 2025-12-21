import numpy as np
import ot
from scipy.spatial.distance import cdist


def cal_2_wasserstein_dist(X: np.ndarray, Y: np.ndarray) -> float:
    #TODO: Implement this function to calculate 2-Wasserstein distance between two point clouds X and Y
    # 2-Wasserstein Distance = sqrt(min sum ||xi - yj||^2)
    # We use uniform weights for the distribution
    n = X.shape[0]
    m = Y.shape[0]
    
    a, b = np.ones((n,)) / n, np.ones((m,)) / m
    
    # Cost matrix: Squared Euclidean distance
    M = cdist(X, Y, metric='sqeuclidean')
    
    # ot.emd2 returns the weighted cost
    wd2_sq = ot.emd2(a, b, M, numItermax=500000)
    
    return np.sqrt(wd2_sq)


def cal_energy_distance(X: np.ndarray, Y: np.ndarray) -> float:
    #TODO: Implement this function to calculate energy distance between two point clouds X and Y
    # Energy Distance = 2 * E[||X - Y||] - E[||X - X'||] - E[||Y - Y'||]
    
    # Helper to calculate mean pairwise euclidean distance
    def mean_dist(A, B):
        # cdist defaults to euclidean distance
        D = cdist(A, B, metric='euclidean')
        return D.mean()

    # Term 1: 2 * Mean distance between X and Y
    term1 = 2 * mean_dist(X, Y)
    
    # Term 2: Mean distance between X and itself
    term2 = mean_dist(X, X)
    
    # Term 3: Mean distance between Y and itself
    term3 = mean_dist(Y, Y)
    
    return term1 - term2 - term3