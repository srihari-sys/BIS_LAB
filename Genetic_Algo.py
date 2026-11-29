import random
import math

# --------------------------------------------------
# PARAMETERS
# --------------------------------------------------

POPULATION_SIZE = 100
GENERATIONS = 100

CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.01

# Standard deviation for Gaussian mutation
SIGMA = 0.05

# Search range
MIN_X = 0.0
MAX_X = 1.0


# --------------------------------------------------
# FITNESS FUNCTION
# f(x) = x * sin(10*pi*x) + 1.0
# --------------------------------------------------

def fitness_function(x):
    return x * math.sin(10 * math.pi * x) + 1.0


# --------------------------------------------------
# INITIALIZE POPULATION
# Real-valued chromosomes
# --------------------------------------------------

def create_population(size):
    population = []

    for _ in range(size):
        x = random.uniform(MIN_X, MAX_X)
        population.append(x)

    return population


# --------------------------------------------------
# TOURNAMENT SELECTION
# --------------------------------------------------

def tournament_selection(population, fitness_scores, k=3):

    # Randomly select k individuals
    selected_indices = random.sample(
        range(len(population)),
        k
    )

    # Find the individual with the highest fitness
    best_index = max(
        selected_indices,
        key=lambda i: fitness_scores[i]
    )

    return population[best_index]


# --------------------------------------------------
# SINGLE-POINT / ARITHMETIC-STYLE REAL CROSSOVER
# --------------------------------------------------

def crossover(parent1, parent2, rate=0.8):

    # No crossover
    if random.random() > rate:
        return parent1, parent2

    # Random mixing point for real-valued solutions
    alpha = random.random()

    child1 = alpha * parent1 + (1 - alpha) * parent2
    child2 = alpha * parent2 + (1 - alpha) * parent1

    return child1, child2


# --------------------------------------------------
# GAUSSIAN MUTATION
# --------------------------------------------------

def gaussian_mutation(x, rate=0.05, sigma=0.05):

    # Apply mutation with given probability
    if random.random() < rate:

        # Generate Gaussian random value
        change = random.gauss(0, sigma)

        # Modify x
        x = x + change

    # Keep x inside [0, 1]
    x = max(MIN_X, min(MAX_X, x))

    return x


# --------------------------------------------------
# GENETIC ALGORITHM
# --------------------------------------------------

def genetic_algorithm():

    # Step 1: Initial population
    population = create_population(POPULATION_SIZE)

    # Store best solution
    best_x = None
    best_fitness = float("-inf")

    # Store fitness history
    history = []

    # ------------------------------------------------
    # GENERATIONS
    # ------------------------------------------------

    for generation in range(GENERATIONS):

        # Step 2: Evaluate fitness
        fitness_scores = []

        for x in population:

            fitness = fitness_function(x)

            fitness_scores.append(fitness)

        # --------------------------------------------
        # Find best individual of this generation
        # --------------------------------------------

        generation_best_index = max(
            range(len(population)),
            key=lambda i: fitness_scores[i]
        )

        generation_best_x = population[generation_best_index]
        generation_best_fitness = fitness_scores[generation_best_index]

        # --------------------------------------------
        # Update overall best
        # --------------------------------------------

        if generation_best_fitness > best_fitness:

            best_fitness = generation_best_fitness
            best_x = generation_best_x

        history.append(best_fitness)

        # Display progress
        print(
            f"Generation {generation + 1:3d} | "
            f"Best x = {best_x:.6f} | "
            f"Best Fitness = {best_fitness:.6f}"
        )

        # --------------------------------------------
        # Create new population
        # --------------------------------------------

        new_population = []

        while len(new_population) < POPULATION_SIZE:

            # Step 3: Tournament selection
            parent1 = tournament_selection(
                population,
                fitness_scores
            )

            parent2 = tournament_selection(
                population,
                fitness_scores
            )

            # Step 4: Crossover
            child1, child2 = crossover(
                parent1,
                parent2,
                CROSSOVER_RATE
            )

            # Step 5: Gaussian mutation
            child1 = gaussian_mutation(
                child1,
                MUTATION_RATE,
                SIGMA
            )

            child2 = gaussian_mutation(
                child2,
                MUTATION_RATE,
                SIGMA
            )

            # Add children
            new_population.append(child1)

            if len(new_population) < POPULATION_SIZE:
                new_population.append(child2)

        # Step 6: Replacement
        population = new_population

    # ------------------------------------------------
    # FINAL RESULT
    # ------------------------------------------------

    print("\n====================================")
    print("FINAL RESULT")
    print("====================================")

    print(f"Best x       = {best_x:.8f}")
    print(f"Best fitness = {best_fitness:.8f}")

    return best_x, best_fitness, history


# --------------------------------------------------
# RUN THE GENETIC ALGORITHM
# --------------------------------------------------

best_x, best_fitness, history = genetic_algorithm()
