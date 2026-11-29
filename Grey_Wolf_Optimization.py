import numpy as np

def grey_wolf_optimizer(obj_func, lb, ub, dim, pack_size=30, max_iter=100):
    """Grey Wolf Optimizer (GWO) with iteration progress tracking.

    Parameters:
      obj_func  : Function to minimize
      lb, ub    : Lower and upper bounds (scalar or numpy array of shape (dim,))
      dim       : Number of dimensions
      pack_size : Population size (number of wolves)
      max_iter  : Maximum number of iterations

    Returns:
      alpha_pos   : Best solution vector found
      alpha_score : Objective function value at best solution
    """
    lb = np.asarray(lb)
    ub = np.asarray(ub)

    positions = np.random.uniform(lb, ub, (pack_size, dim))

    alpha_pos, beta_pos, delta_pos = (
        np.zeros(dim),
        np.zeros(dim),
        np.zeros(dim),
    )
    alpha_score, beta_score, delta_score = float("inf"), float("inf"), float("inf")

    for i in range(pack_size):
        fitness = obj_func(positions[i])
        if fitness < alpha_score:
            delta_score, delta_pos = beta_score, beta_pos.copy()
            beta_score, beta_pos = alpha_score, alpha_pos.copy()
            alpha_score, alpha_pos = fitness, positions[i].copy()
        elif fitness < beta_score:
            delta_score, delta_pos = beta_score, beta_pos.copy()
            beta_score, beta_pos = fitness, positions[i].copy()
        elif fitness < delta_score:
            delta_score, delta_pos = fitness, positions[i].copy()

    print(
        f"Initial Best Fitness (Alpha): {alpha_score:.8e} | Best Pos: {np.round(alpha_pos, 4)}"
    )
    print("-" * 75)

    for t in range(max_iter):
        a = 2 - t * (2 / max_iter)

        for i in range(pack_size):

            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            A1, C1 = 2 * a * r1 - a, 2 * r2
            D_alpha = np.abs(C1 * alpha_pos - positions[i])
            X1 = alpha_pos - A1 * D_alpha

            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            A2, C2 = 2 * a * r1 - a, 2 * r2
            D_beta = np.abs(C2 * beta_pos - positions[i])
            X2 = beta_pos - A2 * D_beta


            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            A3, C3 = 2 * a * r1 - a, 2 * r2
            D_delta = np.abs(C3 * delta_pos - positions[i])
            X3 = delta_pos - A3 * D_delta

            new_pos = (X1 + X2 + X3) / 3.0


            positions[i] = np.clip(new_pos, lb, ub)

        for i in range(pack_size):
            fitness = obj_func(positions[i])

            if fitness < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = fitness, positions[i].copy()
            elif fitness < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = fitness, positions[i].copy()
            elif fitness < delta_score:
                delta_score, delta_pos = fitness, positions[i].copy()

        print(
            f"Iter [{t+1:03d}] | Best Fitness: {alpha_score:.8e} | Best Pos: {np.round(alpha_pos, 4)}"
        )

    return alpha_pos, alpha_score


if __name__ == "__main__":

    def sphere(x):
        return np.sum(x**2)

    best_pos, best_score = grey_wolf_optimizer(
        obj_func=sphere, lb=-10, ub=10, dim=3, pack_size=20, max_iter=20
    )
