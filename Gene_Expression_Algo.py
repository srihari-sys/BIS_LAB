import random
import numpy as np

POP_SIZE = 50
GENERATIONS = 50
HEAD_LENGTH = 5

FUNCTIONS = ['+', '-', '*', '/']
TERMINALS = ['x', '1', '2', '3']

TAIL_LENGTH = HEAD_LENGTH + 1

HEAD = FUNCTIONS + TERMINALS
TAIL = TERMINALS


def create_chromosome():
    head = [random.choice(HEAD)
            for _ in range(HEAD_LENGTH)]

    tail = [random.choice(TAIL)
            for _ in range(TAIL_LENGTH)]

    return head + tail


def create_population():
    return [create_chromosome()
            for _ in range(POP_SIZE)]


def expression(chromosome):

    index = [0]

    def build():

        symbol = chromosome[index[0]]
        index[0] += 1

        if symbol in FUNCTIONS:

            left = build()
            right = build()

            return "(" + left + symbol + right + ")"

        return symbol

    try:
        return build()
    except IndexError:
        return "0"



def calculate(expr, x):

    try:
        return eval(
            expr,
            {"__builtins__": {}},
            {
                "x": x,
                "__builtins__": {},
            }
        )
    except:
        return 0



def fitness(chromosome):

    expr = expression(chromosome)

    x_values = np.array([-3, -2, -1, 0, 1, 2])

    actual = x_values**2 + x_values + 1

    predicted = np.array([
        calculate(expr, x) for x in x_values
    ])

    predicted = np.nan_to_num(
        predicted,
        nan=0,
        posinf=1e10,
        neginf=-1e10
    )

    error = np.mean((actual - predicted)**2)

    return error


def selection(population):

    candidates = random.sample(population, 3)

    return min(candidates, key=fitness)


def mutation(chromosome):

    chromosome = chromosome.copy()

    for i in range(len(chromosome)):

        if random.random() < 0.1:

            if i < HEAD_LENGTH:
                chromosome[i] = random.choice(HEAD)
            else:
                chromosome[i] = random.choice(TAIL)

    return chromosome



def crossover(parent1, parent2):

    point = random.randint(1, len(parent1)-1)

    child = (
        parent1[:point] +
        parent2[point:]
    )

    return child


population = create_population()

best_solution = None
best_fitness = float('inf')

for generation in range(GENERATIONS):

    population.sort(key=fitness)


    if fitness(population[0]) < best_fitness:

        best_solution = population[0].copy()
        best_fitness = fitness(best_solution)

    print("Generation:", generation + 1)
    print("Best Expression:",
          expression(best_solution))
    print("Fitness:", best_fitness)


    if best_fitness == 0:
        break

    new_population = []


    new_population.append(population[0])

    while len(new_population) < POP_SIZE:

        parent1 = selection(population)
        parent2 = selection(population)

        child = crossover(parent1, parent2)

        child = mutation(child)

        new_population.append(child)

    population = new_population


print("\nFINAL RESULT")
print("--------------------")

print("Best Chromosome:", best_solution)

print("Best Expression:",
      expression(best_solution))

print("Best Fitness:", best_fitness)
