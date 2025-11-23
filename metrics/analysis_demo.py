import time
import matplotlib.pyplot as plt
import numpy as np

from metrics.epe import calculate_epe
from optics.core import create_k_grid, create_pupil, create_source_annular, sample_source
from optics.partial_coherence import calculate_intensity_partial_coherence
from solvers.mcmc import solve_sa
from solvers.pgd import solve_pgd


def main():
    print("Running lithography analysis demo (L-shape corner)...")

    N = 128
    dx = 10e-9
    lambda_ = 193e-9
    NA = 0.75
    sigma_inner = 0.5
    sigma_outer = 0.9
    J = 16

    k_x, k_y = create_k_grid(N, dx)
    pupil = create_pupil(k_x, k_y, lambda_, NA)
    source = create_source_annular(k_x, k_y, lambda_, NA, sigma_inner, sigma_outer)
    source_points_rc = sample_source(source, J=J)
    weights = [1.0 / J] * J

    # Build a simple L-shape target pattern
    I_target = np.zeros((N, N))
    I_target[30:100, 40:52] = 1.0  # vertical leg
    I_target[88:100, 40:100] = 1.0  # horizontal leg
    M_init = I_target.copy()

    print("\nOptimizing with PGD...")
    t0 = time.time()
    M_pgd_gray, hist_pgd = solve_pgd(
        M_init, pupil, source_points_rc, weights, I_target, learning_rate=1.0, iters=50
    )
    print(f"PGD done in {time.time() - t0:.2f} s")

    print("\nOptimizing with MCMC (SA)...")
    t0 = time.time()
    M_mcmc, hist_mcmc = solve_sa(
        M_init, pupil, source_points_rc, weights, I_target, T_start=1e-5, cooling_rate=0.99, iters=2000, k_flip=5
    )
    print(f"MCMC done in {time.time() - t0:.2f} s")

    print("\nEvaluating EPE...")
    threshold = 0.5

    I_nominal = calculate_intensity_partial_coherence(I_target, pupil, source_points_rc, weights)
    epe_nominal = calculate_epe(I_nominal, I_target, threshold=threshold)

    M_pgd_binary = (M_pgd_gray > 0.5).astype(float)
    I_pgd = calculate_intensity_partial_coherence(M_pgd_binary, pupil, source_points_rc, weights)
    epe_pgd = calculate_epe(I_pgd, I_target, threshold=threshold)

    I_mcmc = calculate_intensity_partial_coherence(M_mcmc, pupil, source_points_rc, weights)
    epe_mcmc = calculate_epe(I_mcmc, I_target, threshold=threshold)

    print("\n=== EPE Summary (lower is better) ===")
    print(f"1. Nominal (no correction): EPE = {epe_nominal:.4f}")
    print(f"2. PGD (binary mask)     : EPE = {epe_pgd:.4f}")
    print(f"3. MCMC (binary mask)    : EPE = {epe_mcmc:.4f}")

    # Plot masks and wafer images
    plt.figure(figsize=(12, 8))
    plt.subplot(2, 3, 1)
    plt.imshow(M_init, cmap="gray")
    plt.title("Target / Initial")

    plt.subplot(2, 3, 2)
    plt.imshow(M_pgd_binary, cmap="gray")
    plt.title(f"PGD Mask (Binary)\nEPE={epe_pgd:.2f}")

    plt.subplot(2, 3, 3)
    plt.imshow(M_mcmc, cmap="gray")
    plt.title(f"MCMC Mask\nEPE={epe_mcmc:.2f}")

    plt.subplot(2, 3, 4)
    plt.imshow(I_nominal, cmap="hot")
    plt.title(f"Wafer (Uncorrected)\nEPE={epe_nominal:.2f}")

    plt.subplot(2, 3, 5)
    plt.imshow(I_pgd, cmap="hot")
    plt.title("Wafer (PGD)")

    plt.subplot(2, 3, 6)
    plt.imshow(I_mcmc, cmap="hot")
    plt.title("Wafer (MCMC)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
