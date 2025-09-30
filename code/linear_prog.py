from scipy.optimize import linprog
from utils import *

class OptimizationFailedError(Exception):
    def __init__(self, message="LP failed"):
        self.message = message
        super().__init__(self.message)
        
from scipy.optimize import linprog

def optimize_shot_distribution_CT(etvds_per_backend, target_backend_name, tolerance=0.05):
    num_etvds = sum(len(etvds) for etvds in etvds_per_backend.values())
    c = [0] * num_etvds
    index = 0
    for backend_name, etvds in etvds_per_backend.items():
        if backend_name == target_backend_name:
            c[index:index+len(etvds)] = [etvd for etvd in etvds]
        index += len(etvds)

    A_eq = []
    b_eq = []

    # Fraction sums to 1
    for backend, etvds in etvds_per_backend.items():
        row = []
        for b, etvds_list in etvds_per_backend.items():
            if b == backend:
                row.extend([1] * len(etvds_list))
            else:
                row.extend([0] * len(etvds_list))
        A_eq.append(row)
        b_eq.append(1)

    A_ub = []
    b_ub = []
    backends = list(etvds_per_backend.keys())

    #######
    # (1 - e)B <= A <= (1 + e)B
    # (1 - e)A <= B <= (1 + e)A
    # Combine the two inequalities to get:
    # (1 / (1 + e))A <= (B <= 1 + e)B
    # Then
    # A - (1 + e)B <= 0
    # -A + 1 / (1 + e)B <= 0

    for i, backend_i in enumerate(backends):
        for j, backend_j in enumerate(backends[i+1:], start=i+1):
            row_upper = [0] * num_etvds
            row_lower = [0] * num_etvds
            index_i = sum(len(etvds_per_backend[b]) for b in backends[:i])
            index_j = sum(len(etvds_per_backend[b]) for b in backends[:j])

            # row_upper appends A, row_lower appends -A
            for etvd_value in etvds_per_backend[backend_i]:
                row_upper[index_i] = etvd_value
                row_lower[index_i] = -etvd_value
                index_i += 1

            # row_upper appends -(1+e)B, row_lower appends (1-e)B -> 1/(1+e)B
            for etvd_value in etvds_per_backend[backend_j]:
                row_upper[index_j] = -etvd_value * (1 + tolerance)
                row_lower[index_j] = etvd_value / (1 + tolerance)
                index_j += 1

            A_ub.append(row_upper)
            A_ub.append(row_lower)
            b_ub.extend([0, 0])

    bounds = [(0, 1) for _ in range(num_etvds)]
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

    if not res.success:
        raise OptimizationFailedError(f"Optimization failed for CT: {res.message}")

    shot_distributions = {}
    shot_index = 0

    for backend, etvds in etvds_per_backend.items():
        shot_distributions[backend] = res.x[shot_index:shot_index + len(etvds)]
        shot_index += len(etvds)
        
    for backend, etvds in etvds_per_backend.items():
        fractions = shot_distributions[backend]
        sum_all = sum(etvd * fraction for etvd, fraction in zip(etvds, fractions))
        # print(f"Sum of ETVDs for {backend}: {sum_all:.30f}")

    return shot_distributions