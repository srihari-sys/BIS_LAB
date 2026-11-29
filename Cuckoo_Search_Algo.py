import numpy as np
import scipy.special as sp

def simulate_pv_characteristics(D):

    V = 40.0 * (1.0 - D) + 5.0

    P = 150.0 * np.sin(np.pi * D) + 80.0 * np.sin(3.0 * np.pi * D) + 40.0 * np.cos(5.0 * np.pi * D)
    P = max(0.0, float(P))

    I = P / V if V > 0 else 0.0

    return V, I, P

def cuckoo_search_mppt(n=25, pa=0.25, alpha=0.5, max_iter=30, d_min=0.05, d_max=0.95):


    beta = 1.5
    sigma = (sp.gamma(1 + beta) * np.sin(np.pi * beta / 2) /
            (sp.gamma((1 + beta) / 2) * beta * 2**((beta - 1) / 2)))**(1 / beta)


    t = 0


    nests = d_min + (d_max - d_min) * np.random.rand(n)


    fitness = np.zeros(n)
    voltages = np.zeros(n)
    currents = np.zeros(n)

    for i in range(n):
        v, c, p = simulate_pv_characteristics(nests[i])
        voltages[i], currents[i], fitness[i] = v, c, p


    best_idx = np.argmax(fitness)
    best_nest = nests[best_idx]
    best_fitness = fitness[best_idx]
    best_voltage = voltages[best_idx]
    best_current = currents[best_idx]

    print(f"{'Iter':<6} | {'Duty Cycle (D)':<14} | {'Voltage (V)':<12} | {'Current (A)':<12} | {'Power (W)':<10}")
    print("-" * 65)


    while t < max_iter:
        t += 1

        for i in range(n):
            u = np.random.randn() * sigma
            v = np.random.randn()
            levy_step = u / (abs(v)**(1 / beta))

            step_size = alpha * levy_step * (nests[i] - best_nest)
            x_new = nests[i] + step_size * np.random.randn()
            x_new = np.clip(x_new, d_min, d_max)

            v_new, c_new, f_new = simulate_pv_characteristics(x_new)

            j = np.random.randint(0, n)

            if f_new > fitness[j]:
                nests[j] = x_new
                fitness[j] = f_new
                voltages[j] = v_new
                currents[j] = c_new

        sort_idx = np.argsort(fitness)
        fitness = fitness[sort_idx]
        nests = nests[sort_idx]
        voltages = voltages[sort_idx]
        currents = currents[sort_idx]

        for i in range(n):
            if np.random.rand() < pa:
                r1, r2 = np.random.randint(0, n, size=2)
                rand_step = np.random.rand() * (nests[r1] - nests[r2])

                nests[i] = np.clip(nests[i] + rand_step, d_min, d_max)
                voltages[i], currents[i], fitness[i] = simulate_pv_characteristics(nests[i])

        current_best_idx = np.argmax(fitness)
        if fitness[current_best_idx] > best_fitness:
            best_fitness = fitness[current_best_idx]
            best_nest = nests[current_best_idx]
            best_voltage = voltages[current_best_idx]
            best_current = currents[current_best_idx]


        print(f"{t:<6d} | {best_nest:<14.4f} | {best_voltage:<12.2f} | {best_current:<12.2f} | {best_fitness:<10.2f}")


    print("\n" + "=" * 45)
    print("      FINAL OPTIMAL MPPT TRACKING RESULT      ")

    print(f"Optimal Duty Cycle (D) : {best_nest:.4f}")
    print(f"Optimal Voltage (Vmp)  : {best_voltage:.2f} V")
    print(f"Optimal Current (Imp)  : {best_current:.2f} A")
    print(f"Maximum Power (Pmax)   : {best_fitness:.2f} W")


    return best_nest, best_voltage, best_current, best_fitness

if __name__ == "__main__":
    cuckoo_search_mppt(alpha=0.5)
