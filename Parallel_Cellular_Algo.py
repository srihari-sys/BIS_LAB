import random

def fitness(x):
    return x**2 - 4*x + 4

ROWS = 10
COLS = 10
ITERATIONS = 100

MIN_X = -10
MAX_X = 10

grid = []

for i in range(ROWS):
    row = []

    for j in range(COLS):
        x = random.uniform(MIN_X, MAX_X)
        row.append(x)

    grid.append(row)

def get_neighbors(grid, row, col):

    neighbors = []

    for i in range(row - 1, row + 2):
        for j in range(col - 1, col + 2):

            if i == row and j == col:
                continue

            if 0 <= i < ROWS and 0 <= j < COLS:
                neighbors.append(grid[i][j])

    return neighbors


best_x = grid[0][0]
best_fitness = fitness(best_x)

for iteration in range(ITERATIONS):

    new_grid = []

    for i in range(ROWS):

        new_row = []

        for j in range(COLS):

            current_x = grid[i][j]

            neighbors = get_neighbors(grid, i, j)

            candidates = neighbors + [current_x]

            best_neighbor = min(
                candidates,
                key=fitness
            )

            new_row.append(best_neighbor)

        new_grid.append(new_row)

    grid = new_grid

    for i in range(ROWS):

        for j in range(COLS):

            current_x = grid[i][j]
            current_fitness = fitness(current_x)

            if current_fitness < best_fitness:

                best_x = current_x
                best_fitness = current_fitness


    print(
        f"Generation {iteration + 1:3d} | "
        f"Best x = {best_x:.6f} | "
        f"Best Fitness = {best_fitness:.6f}"
    )

print("\nFinal Result")
print("Best x =", best_x)
print("Best fitness =", best_fitness)
