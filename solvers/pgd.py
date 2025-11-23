import numpy as np
from optics.partial_coherence import (
    calculate_intensity_partial_coherence,
    calculate_gradient_partial_coherence,
)


def solve_pgd(M_init, pupil, source_points_rc, weights, I_target, learning_rate, iters):
    """
    Projected gradient descent for mask optimization under partial coherence.
    """
    M = M_init.copy()
    loss_history = []

    print(f"Starting PGD solver... shape={M.shape}, lr={learning_rate}, iters={iters}")

    for k in range(iters):
        grad = calculate_gradient_partial_coherence(M, pupil, source_points_rc, weights, I_target)
        M = M - learning_rate * grad
        M = np.clip(M, a_min=0.0, a_max=1.0)

        if k % 10 == 0:
            I_sim = calculate_intensity_partial_coherence(M, pupil, source_points_rc, weights)
            loss = np.mean((I_sim - I_target) ** 2)
            loss_history.append(loss)
            print(f"  Iter {k}/{iters}, Loss: {loss:.6f}")

    print("PGD solve complete")
    return M, loss_history
