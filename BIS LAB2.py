import random

# ==========================================
# PARTICLE SWARM OPTIMIZATION
# ==========================================

# 1. DEFINE OBJECTIVE FUNCTION
def objective_function(position):
    x, y = position
    return x**2 + y**2

# ==========================================
# 2. INITIALIZE PSO PARAMETERS
# ==========================================
NUM_PARTICLES = 30
MAX_ITERATIONS = 100
W = 0.5       # Inertia weight
C1 = 1.5     # Cognitive coefficient
C2 = 1.5     # Social coefficient

# Search space limits
MIN_X = -10
MAX_X = 10

# ==========================================
# 3. INITIALIZE PARTICLES
# ==========================================
particles = []
for i in range(NUM_PARTICLES):
    position = [
        random.uniform(MIN_X, MAX_X),
        random.uniform(MIN_X, MAX_X)
    ]
    velocity = [
        random.uniform(-1, 1),
        random.uniform(-1, 1)
    ]
    particles.append({
        "position": position,
        "velocity": velocity,
        "best_position": position[:],
        "best_fitness": objective_function(position)
    })

# ==========================================
# 4. INITIALIZE GLOBAL BEST
# ==========================================
global_best_particle = min(
    particles,
    key=lambda p: p["best_fitness"]
)
global_best_position = global_best_particle["best_position"][:]
global_best_fitness = global_best_particle["best_fitness"]

# ==========================================
# 5. UPDATE PARTICLES AND ITERATE
# ==========================================
for iteration in range(MAX_ITERATIONS):
    for particle in particles:
        position = particle["position"]
        velocity = particle["velocity"]

        # Update velocity and position
        for d in range(2):
            r1 = random.random()
            r2 = random.random()
            velocity[d] = (
                W * velocity[d]
                + C1 * r1 * (particle["best_position"][d] - position[d])
                + C2 * r2 * (global_best_position[d] - position[d])
            )
            position[d] += velocity[d]

            # Keep position within search space
            position[d] = max(MIN_X, min(MAX_X, position[d]))

        # ==================================
        # 6. EVALUATE FITNESS
        # ==================================
        fitness = objective_function(position)

        # Update personal best
        if fitness < particle["best_fitness"]:
            particle["best_fitness"] = fitness
            particle["best_position"] = position[:]

        # Update global best
        if fitness < global_best_fitness:
            global_best_fitness = fitness
            global_best_position = position[:]

    print("Iteration:", iteration + 1, "Best Value:", round(global_best_fitness, 8))

# ==========================================
# 7. DISPLAY BEST SOLUTION
# ==========================================
print("\n--- PSO OPTIMIZATION RESULT ---")
print("Best Position (x, y):", global_best_position)
print("Minimum Function Value:", global_best_fitness)


