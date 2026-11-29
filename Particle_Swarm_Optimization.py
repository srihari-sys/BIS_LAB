import numpy as np

def particle_swarm_optimization(
    f, A=9, W=1.0, C1=1.0, C2=1.0, max_iter=5, Xi_init=None, R1_list=None, R2_list=None
):

    Xi = np.array(Xi_init, dtype=float) if Xi_init is not None else np.random.uniform(-10, 10, A)
    Vi = np.zeros(A, dtype=float)  

    Pbest_i = np.copy(Xi)
    pbest_scores = np.array([f(x) for x in Xi])

    gbest_idx = np.argmax(pbest_scores)
    Gbest = Pbest_i[gbest_idx]

    print("=== INITIAL STATE (Iteration 0) ===")
    print(f"Population Size (A): {A}")
    print(f"Inertia Weight (W): {W}, Cognitive (C1): {C1}, Social (C2): {C2}\n")
    for i in range(A):
        print(
            f"Particle {i+1}: Xi = {Xi[i]:7.4f} | Vi = {Vi[i]:7.4f} | "
            f"Fitness = {pbest_scores[i]:8.4f} | Pbest = {Pbest_i[i]:7.4f}"
        )
    print(f"Initial Gbest: {Gbest:.4f}\n")

    for t in range(max_iter):
        print(f"=== ITERATION {t+1} ===")

        R1 = R1_list[t] if (R1_list is not None and t < len(R1_list)) else np.random.rand()
        R2 = R2_list[t] if (R2_list is not None and t < len(R2_list)) else np.random.rand()
        print(f"R1 = {R1:.4f}, R2 = {R2:.4f}")

        inertia_term = W * Vi
        cognitive_term = C1 * R1 * (Pbest_i - Xi)
        social_term = C2 * R2 * (Gbest - Xi)

        Vi = inertia_term + cognitive_term + social_term

        Xi = Xi + Vi

        scores = np.array([f(x) for x in Xi])

        for i in range(A):
            if scores[i] > pbest_scores[i]:
                pbest_scores[i] = scores[i]
                Pbest_i[i] = Xi[i]

        gbest_idx = np.argmax(pbest_scores)
        Gbest = Pbest_i[gbest_idx]

        for i in range(A):
            print(
                f"Particle {i+1}: Vi = {Vi[i]:8.4f} | Xi = {Xi[i]:8.4f} | "
                f"Fitness = {scores[i]:8.4f} | Pbest = {Pbest_i[i]:8.4f}"
            )
        print(f"Gbest at Iteration {t+1}: {Gbest:.4f}\n")


def f(x):
    return -(x**2) + 5 * x + 20


if __name__ == "__main__":

    A = 9       
    W = 1.0      
    C1 = 1.0     
    C2 = 1.0     

    Xi_init = [-9.6, -6.0, -2.6, -1.1, 0.6, 2.3, 2.8, 8.3, 10.0]

    R1_list = [0.213, 0.113, 0.178]
    R2_list = [0.876, 0.706, 0.507]

    particle_swarm_optimization(
        f=f,
        A=A,
        W=W,
        C1=C1,
        C2=C2,
        max_iter=5,
        Xi_init=Xi_init,
        R1_list=R1_list,
        R2_list=R2_list,
    )
