import random

# ==========================================
# PUBLIC VEHICLE SCHEDULING USING GA
# ==========================================

# Problem parameters
NUM_VEHICLES = 18
NUM_STOPS = 18
POPULATION_SIZE = 60
GENERATIONS = 100
CROSSOVER_RATE = 0.75
MUTATION_RATE = 0.005
SCHEDULING_INTERVAL = 8
STOP_TIME = 0.25
TRAVEL_TIME = 2.9

# ==========================================
# CREATE CHROMOSOME
# ==========================================
def create_chromosome():
    chromosome = list(range(1, NUM_VEHICLES + 1))
    random.shuffle(chromosome)
    return chromosome

# ==========================================
# CREATE INITIAL POPULATION
# ==========================================
def create_population():
    population = []
    for i in range(POPULATION_SIZE):
        chromosome = create_chromosome()
        population.append(chromosome)
    return population

# ==========================================
# FITNESS FUNCTION
# ==========================================
def calculate_fitness(chromosome):
    penalty = 0
    for i in range(NUM_VEHICLES - 1):
        difference = abs(chromosome[i] - chromosome[i + 1])
        if difference < 2:
            penalty += 10
        elif difference > 10:
            penalty += 5

    operating_time = (NUM_STOPS * TRAVEL_TIME + NUM_STOPS * STOP_TIME)
    total_cost = operating_time + penalty
    fitness = 1 / (1 + total_cost)
    return fitness

# ==========================================
# SELECTION - ROULETTE WHEEL
# ==========================================
def selection(population):
    fitness_values = []
    for chromosome in population:
        fitness = calculate_fitness(chromosome)
        fitness_values.append(fitness)

    total_fitness = sum(fitness_values)
    probabilities = []
    for fitness in fitness_values:
        probabilities.append(fitness / total_fitness)

    parent1 = random.choices(population, weights=probabilities, k=1)[0]
    parent2 = random.choices(population, weights=probabilities, k=1)[0]
    return parent1, parent2

# ==========================================
# ONE-POINT CROSSOVER
# ==========================================
def one_point_crossover(parent1, parent2):
    if random.random() > CROSSOVER_RATE:
        return parent1[:], parent2[:]

    point = random.randint(1, NUM_VEHICLES - 2)
    child1 = parent1[:point]
    child2 = parent2[:point]

    for gene in parent2:
        if gene not in child1:
            child1.append(gene)

    for gene in parent1:
        if gene not in child2:
            child2.append(gene)

    return child1, child2

# ==========================================
# TWO-POINT CROSSOVER
# ==========================================
def two_point_crossover(parent1, parent2):
    if random.random() > CROSSOVER_RATE:
        return parent1[:], parent2[:]

    point1, point2 = sorted(random.sample(range(NUM_VEHICLES), 2))
    child1 = parent1[:]
    child2 = parent2[:]

    child1[point1:point2] = parent2[point1:point2]
    child2[point1:point2] = parent1[point1:point2]

    child1 = repair(child1)
    child2 = repair(child2)
    return child1, child2

# ==========================================
# REPAIR CHROMOSOME
# ==========================================
def repair(chromosome):
    missing = []
    for vehicle in range(1, NUM_VEHICLES + 1):
        if vehicle not in chromosome:
            missing.append(vehicle)

    used = set()
    missing_index = 0

    for i in range(len(chromosome)):
        if chromosome[i] in used:
            chromosome[i] = missing[missing_index]
            missing_index += 1
        else:
            used.add(chromosome[i])

    return chromosome

# ==========================================
# MUTATION
# ==========================================
def mutation(chromosome):
    for i in range(NUM_VEHICLES):
        if random.random() < MUTATION_RATE:
            j = random.randint(0, NUM_VEHICLES - 1)
            chromosome[i], chromosome[j] = chromosome[j], chromosome[i]
    return chromosome

# ==========================================
# GENETIC ALGORITHM
# ==========================================
def genetic_algorithm():
    population = create_population()
    best_solution = None
    best_fitness = -1

    for generation in range(GENERATIONS):
        new_population = []

        # ELITISM
        best_chromosome = max(population, key=calculate_fitness)
        new_population.append(best_chromosome[:])

        # CREATE NEW GENERATION
        while len(new_population) < POPULATION_SIZE:
            parent1, parent2 = selection(population)
            child1, child2 = one_point_crossover(parent1, parent2)

            child1 = mutation(child1)
            child2 = mutation(child2)

            new_population.append(child1)
            if len(new_population) < POPULATION_SIZE:
                new_population.append(child2)

        population = new_population

        # FIND BEST SOLUTION
        current_best = max(population, key=calculate_fitness)
        current_fitness = calculate_fitness(current_best)

        if current_fitness > best_fitness:
            best_fitness = current_fitness
            best_solution = current_best[:]

        print("Generation:", generation + 1, "Best Fitness:", round(best_fitness, 6))

    return best_solution, best_fitness

# ==========================================
# MAIN PROGRAM
# ==========================================
best_solution, best_fitness = genetic_algorithm()

print("\n===================================")
print("OPTIMAL VEHICLE SCHEDULING")
print("===================================")
print("Best Vehicle Schedule:", best_solution)
print("Best Fitness:", round(best_fitness, 6))
print("Number of Vehicles:", NUM_VEHICLES)
print("Number of Bus Stops:", NUM_STOPS)
print("Scheduling Interval:", SCHEDULING_INTERVAL, "minutes")
print("Travel Time Between Stops:", TRAVEL_TIME, "minutes")
print("Stop Service Time:", STOP_TIME, "minutes")
