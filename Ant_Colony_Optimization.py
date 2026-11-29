import numpy as np
import matplotlib.pyplot as plt
import time

class FastACO_TSP:
    def __init__(self, city_coords, n_ants=10, n_iterations=30, alpha=1.0, beta=3.0, decay=0.1, Q=100.0):
        self.coords = np.array(city_coords)
        self.n_cities = len(city_coords)
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.decay = decay
        self.Q = Q

        self.dist_matrix = np.linalg.norm(self.coords[:, np.newaxis] - self.coords[np.newaxis, :], axis=2)

        with np.errstate(divide='ignore'):
            self.eta = 1.0 / self.dist_matrix
            np.fill_diagonal(self.eta, 0)

        self.eta_beta = self.eta ** self.beta
        self.pheromones = np.ones((self.n_cities, self.n_cities))

    def run(self):
        start_time = time.perf_counter()
        best_tour = None
        best_length = float('inf')

        for iteration in range(1, self.n_iterations + 1):
            tours = np.zeros((self.n_ants, self.n_cities), dtype=int)
            visited = np.zeros((self.n_ants, self.n_cities), dtype=bool)

            start_cities = np.random.randint(0, self.n_cities, size=self.n_ants)
            tours[:, 0] = start_cities
            visited[np.arange(self.n_ants), start_cities] = True

            tau_alpha = self.pheromones ** self.alpha
            attractiveness = tau_alpha * self.eta_beta

            for step in range(1, self.n_cities):
                current_cities = tours[:, step - 1]
                probs = attractiveness[current_cities, :]
                probs[visited] = 0.0

                prob_sums = probs.sum(axis=1, keepdims=True)
                zero_mask = (prob_sums == 0).squeeze()
                if np.any(zero_mask):
                    probs[zero_mask] = (~visited[zero_mask]).astype(float)
                    prob_sums = probs.sum(axis=1, keepdims=True)

                probs /= prob_sums

                cum_probs = np.cumsum(probs, axis=1)
                r = np.random.rand(self.n_ants, 1)
                next_cities = (cum_probs < r).sum(axis=1)

                tours[:, step] = next_cities
                visited[np.arange(self.n_ants), next_cities] = True

            from_cities = tours
            to_cities = np.roll(tours, -1, axis=1)
            lengths = self.dist_matrix[from_cities, to_cities].sum(axis=1)

            iter_min_dist = np.min(lengths)
            min_idx = np.argmin(lengths)

            if lengths[min_idx] < best_length:
                best_length = lengths[min_idx]
                best_tour = tours[min_idx]

            print(f"Iteration {iteration:02d} | Iteration Best: {iter_min_dist:.2f} | Overall Best: {best_length:.2f}")

            # Evaporation + Deposit
            self.pheromones *= (1.0 - self.decay)
            deposit_matrix = np.zeros_like(self.pheromones)
            deposits = self.Q / lengths
            np.add.at(deposit_matrix, (from_cities, to_cities), deposits[:, np.newaxis])
            np.add.at(deposit_matrix, (to_cities, from_cities), deposits[:, np.newaxis])
            self.pheromones += deposit_matrix

        elapsed_time = time.perf_counter() - start_time
        full_best_tour = np.append(best_tour, best_tour[0])
        return full_best_tour, best_length, elapsed_time


def plot_tsp_route(coords, best_tour, best_distance):

    plt.figure(figsize=(8, 6))

    tour_coords = coords[best_tour]

    plt.scatter(coords[:, 0], coords[:, 1], c='red', s=200, zorder=5, label='Cities')

    for i, (x, y) in enumerate(coords):
        plt.annotate(f" City {i}\n({x},{y})", (x, y), fontsize=11, fontweight='bold', ha='left', va='bottom')

    plt.plot(tour_coords[:, 0], tour_coords[:, 1], 'b-o', linewidth=2, markersize=8, label='Optimal Route')

    for i in range(len(best_tour) - 1):
        start = coords[best_tour[i]]
        end = coords[best_tour[i+1]]
        plt.annotate(
            '', xy=end, xytext=start,
            arrowprops=dict(arrowstyle="->", color="blue", lw=1.5, mutation_scale=15)
        )

    plt.title(f"Ant Colony Optimization — 5 City TSP\nMin Distance: {best_distance:.2f}", fontsize=14, fontweight='bold')
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()



if __name__ == "__main__":

    cities_5 = np.array([
        [10, 20],
        [90, 80],
        [90, 30],
        [40, 60],
        [50, 60],
        [50, 50],
        [40, 70]
    ])

    aco = FastACO_TSP(
        city_coords=cities_5,
        n_ants=2,
        n_iterations=50,
        alpha=1.0,
        beta=3.0,
        decay=0.1
    )

    best_tour, min_dist, runtime = aco.run()

    print(f"Optimal City Route: {list(best_tour)}")
    print(f"Total Distance:     {min_dist:.2f}")
    print(f"Execution Time:     {runtime:.4f} seconds")

    plot_tsp_route(cities_5, best_tour, min_dist)
