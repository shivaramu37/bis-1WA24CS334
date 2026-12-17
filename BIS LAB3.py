import random
import math

# ==========================================
# ANT COLONY OPTIMIZATION (ACO)
# ==========================================

# 1. DEFINE CITIES USING (X, Y) COORDINATES
cities = [
    (0, 0),
    (2, 3),
    (5, 2),
    (6, 6),
    (8, 3)
]
NUM_CITIES = len(cities)

# ==========================================
# 2. CALCULATE DISTANCE BETWEEN CITIES
# ==========================================
def distance(city1, city2):
    x1, y1 = cities[city1]
    x2, y2 = cities[city2]
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

# ==========================================
# 3. CREATE DISTANCE MATRIX
# ==========================================
distances = [
    [distance(i, j) if i != j else 0 for j in range(NUM_CITIES)]
    for i in range(NUM_CITIES)
]

# ==========================================
# 4. INITIALIZE ACO PARAMETERS
# ==========================================
NUM_ANTS = 10
NUM_ITERATIONS = 50
ALPHA = 1.0       # Importance of pheromone
BETA = 2.0        # Importance of distance
RHO = 0.5         # Pheromone evaporation rate
INITIAL_PHEROMONE = 1.0
Q = 100.0         # Pheromone deposit constant

# Initialize pheromone trails
pheromone = [
    [INITIAL_PHEROMONE for _ in range(NUM_CITIES)]
    for _ in range(NUM_CITIES)
]

# ==========================================
# 5. CHOOSE NEXT CITY PROBABILISTICALLY
# ==========================================
def choose_next_city(current_city, unvisited):
    probabilities = []
    for city in unvisited:
        pheromone_value = pheromone[current_city][city] ** ALPHA
        heuristic_value = (1.0 / distances[current_city][city]) ** BETA
        probabilities.append(pheromone_value * heuristic_value)

    total = sum(probabilities)
    probabilities = [p / total for p in probabilities]

    return random.choices(unvisited, weights=probabilities, k=1)[0]

# ==========================================
# 6. CONSTRUCT ROUTE FOR ONE ANT
# ==========================================
def construct_route():
    start = random.randrange(NUM_CITIES)
    route = [start]
    unvisited = set(range(NUM_CITIES))
    unvisited.remove(start)

    while unvisited:
        next_city = choose_next_city(route[-1], list(unvisited))
        route.append(next_city)
        unvisited.remove(next_city)

    return route

# ==========================================
# 7. CALCULATE TOTAL ROUTE LENGTH
# ==========================================
def route_length(route):
    total_distance = 0
    for i in range(len(route)):
        current_city = route[i]
        next_city = route[(i + 1) % len(route)]
        total_distance += distances[current_city][next_city]
    return total_distance

# ==========================================
# 8. UPDATE PHEROMONE TRAILS
# ==========================================
def update_pheromones(routes):
    # PHEROMONE EVAPORATION
    for i in range(NUM_CITIES):
        for j in range(NUM_CITIES):
            pheromone[i][j] *= (1 - RHO)

    # PHEROMONE DEPOSITION
    for route in routes:
        length = route_length(route)
        deposit = Q / length

        for i in range(len(route)):
            a = route[i]
            b = route[(i + 1) % len(route)]
            pheromone[a][b] += deposit
            pheromone[b][a] += deposit

# ==========================================
# 9. RUN ANT COLONY OPTIMIZATION
# ==========================================
best_route = None
best_distance = float("inf")

for iteration in range(NUM_ITERATIONS):
    routes = []
    for ant in range(NUM_ANTS):
        route = construct_route()
        routes.append(route)
        length = route_length(route)

        if length < best_distance:
            best_distance = length
            best_route = route[:]

    update_pheromones(routes)

    print("Iteration:", iteration + 1, "Best Distance:", round(best_distance, 4))

# ==========================================
# 10. DISPLAY BEST SOLUTION
# ==========================================
print("\n--- ACO RESULT ---")
print("Best Route:", [city + 1 for city in best_route])
print("Shortest Distance:", round(best_distance, 4))
print("Return to Starting City:", best_route[0] + 1)
