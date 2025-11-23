import numpy as np
from optics.partial_coherence import calculate_intensity_partial_coherence


def propose_move(M_current, k=1):
    """Flip k random pixels in the mask."""
    M_new = M_current.copy()
    N = M_new.shape[0]

    row_indices = np.random.randint(0, N, size=k)
    col_indices = np.random.randint(0, N, size=k)
    M_new[row_indices, col_indices] = 1 - M_new[row_indices, col_indices]

    return M_new


def solve_sa(
    M_init,
    pupil,
    source_points_rc,
    weights,
    I_target,
    T_start,
    cooling_rate,
    iters,
    k_flip=1,
):
    """
    Simulated annealing (Metropolis) optimizer for binary mask patterns.
    """
    M_curr = np.round(M_init).astype(float)

    I_sim = calculate_intensity_partial_coherence(M_curr, pupil, source_points_rc, weights)
    J_curr = np.mean((I_sim - I_target) ** 2)

    loss_history = [J_curr]
    T = T_start

    print(f"Starting MCMC (SA) solver... T_start={T_start}, cooling={cooling_rate}")

    for i in range(iters):
        M_new = propose_move(M_curr, k=k_flip)

        I_new = calculate_intensity_partial_coherence(M_new, pupil, source_points_rc, weights)
        J_new = np.mean((I_new - I_target) ** 2)

        dJ = J_new - J_curr

        accept = dJ < 0 or np.random.rand() < np.exp(-dJ / T)
        if accept:
            M_curr = M_new
            J_curr = J_new

        T = T * cooling_rate

        loss_history.append(J_curr)

        if i % 50 == 0:
            print(f"  Iter {i}/{iters}, Loss: {J_curr:.6f}, T: {T:.5f}")

    print("MCMC solve complete")
    return M_curr, loss_history
