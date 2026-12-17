import math
import random

# ============================================================
# FDA-MIMO FREQUENCY OFFSET OPTIMIZATION
# CUCKOO SEARCH ALGORITHM
# Pure Python: no NumPy or Matplotlib
# ============================================================

# -------------------- PARAMETERS -----------------------------
N = 30                  # Number of array elements
NP = 20                 # Number of nests
MAX_ITER = 20           # Maximum iterations
PA = 0.25               # Probability of discovering a nest
F_MIN = 0.0             # Minimum frequency offset (Hz)
F_MAX = 3000.0          # Maximum frequency offset (Hz)
C = 3.0e8               # Speed of light (m/s)
F0 = 10.0e9             # Carrier frequency (Hz)
D = C / (2.0 * F0)      # Element spacing: half wavelength
R0 = 100000.0            # Desired target range (m)
THETA0 = 0.0             # Desired target angle (degrees)
TP = 0.1e-3             # Pulse duration (seconds)
BETA = 1.5               # Levy-flight parameter
ALPHA = 0.01             # Levy-flight step scale

# Numerical grid: practical approximation
TIME_SAMPLES = [TP * i / 10.0 for i in range(11)]
RANGE_SAMPLES = [50000.0 + i * 100000.0 / 30.0 for i in range(31)]
ANGLE_SAMPLES = [-90.0 + i * 180.0 / 36.0 for i in range(37)]

# Exclude a small target neighborhood from sidelobe energy
RANGE_GUARD = 5000.0
ANGLE_GUARD = 5.0
random.seed(42)

# ============================================================
# 1. FDA-MIMO ARRAY FACTOR
# Based on the signal model in the research paper
# ============================================================
def array_factor(offsets, t, r, theta):
    """
    Calculate the complex FDA array factor.
    offsets: frequency offsets for N elements, in Hz
    t: time in seconds
    r: range in meters
    theta: observation angle in degrees
    """
    theta_rad = math.radians(theta)
    theta0_rad = math.radians(THETA0)
    total_real = 0.0
    total_imag = 0.0

    for n in range(N):
        frequency = F0 + offsets[n]
        # Range-angle propagation difference
        propagation = ((r - R0) - n * D * (math.sin(theta_rad) - math.sin(theta0_rad))) / C
        phase = 2.0 * math.pi * frequency * (t - propagation)
        total_real += math.cos(phase)
        total_imag += math.sin(phase)

    return total_real, total_imag

def array_power(offsets, t, r, theta):
    """Return squared magnitude of the array factor."""
    real, imag = array_factor(offsets, t, r, theta)
    return real * real + imag * imag

# ============================================================
# 2. OBJECTIVE FUNCTION
# Minimize normalized sidelobe energy
# ============================================================
def objective(offsets):
    """
    Lower fitness means a better frequency-offset solution.
    The target neighborhood is excluded from the sidelobe
    calculation. Sidelobe power is normalized by the ideal
    coherent array power N^2.
    """
    sidelobe_energy = 0.0
    sample_count = 0

    for t in TIME_SAMPLES:
        for r in RANGE_SAMPLES:
            for theta in ANGLE_SAMPLES:
                # Exclude the target region
                is_target_region = (abs(r - R0) <= RANGE_GUARD and abs(theta - THETA0) <= ANGLE_GUARD)
                if is_target_region:
                    continue

                power = array_power(offsets, t, r, theta)
                # Maximum coherent power for N unit elements
                normalized_power = power / (N * N)
                sidelobe_energy += normalized_power
                sample_count += 1

    if sample_count == 0:
        return float("inf")
    return sidelobe_energy / sample_count

# ============================================================
# 3. LEVY FLIGHT USING MANTEGNA'S METHOD
# ============================================================
def levy_flight():
    """
    Generate one Levy-distributed random step.
    Uses the gamma function and Gaussian random variables.
    """
    numerator = (math.gamma(1.0 + BETA) * math.sin(math.pi * BETA / 2.0))
    denominator = (math.gamma((1.0 + BETA) / 2.0) * BETA * (2.0 ** ((BETA - 1.0) / 2.0)))
    sigma_u = (numerator / denominator) ** (1.0 / BETA)
    u = random.gauss(0.0, sigma_u)
    v = random.gauss(0.0, 1.0)

    # Avoid division by zero
    v = v if abs(v) > 1e-12 else 1e-12
    return u / (abs(v) ** (1.0 / BETA))

# ============================================================
# 4. BOUNDARY HANDLING
# ============================================================
def enforce_bounds(nest):
    """Keep all frequency offsets within allowed limits."""
    for i in range(len(nest)):
        nest[i] = max(F_MIN, min(F_MAX, nest[i]))
    return nest

# ============================================================
# 5. INITIALIZE RANDOM NESTS
# ============================================================
def initialize_nests():
    nests = []
    for _ in range(NP):
        nest = [random.uniform(F_MIN, F_MAX) for _ in range(N)]
        nests.append(nest)
    return nests

# ============================================================
# 6. CUCKOO SEARCH OPTIMIZATION
# ============================================================
def cuckoo_search():
    nests = initialize_nests()

    # Evaluate the initial population
    fitness = [objective(nest) for nest in nests]
    best_index = min(range(NP), key=lambda i: fitness[i])
    best_nest = nests[best_index][:]
    best_fitness = fitness[best_index]

    print("=" * 60)
    print("FDA-MIMO CUCKOO SEARCH OPTIMIZATION")
    print("=" * 60)
    print("Initial best fitness:", best_fitness)

    # ---------------- Main iteration loop ----------------
    for iteration in range(1, MAX_ITER + 1):
        # ----------------------------------------------------
        # STEP A: Generate new solutions using Levy flights
        # ----------------------------------------------------
        for i in range(NP):
            step = levy_flight()
            candidate = []

            for j in range(N):
                new_value = nests[i][j] + ALPHA * step * (nests[i][j] - best_nest[j])
                candidate.append(new_value)

            candidate = enforce_bounds(candidate)
            candidate_fitness = objective(candidate)

            # Randomly select a nest to challenge
            j = random.randrange(NP)
            if candidate_fitness < fitness[j]:
                nests[j] = candidate[:]
                fitness[j] = candidate_fitness

        # ----------------------------------------------------
        # STEP B: Discover some nests and replace them
        # ----------------------------------------------------
        for i in range(NP):
            if random.random() < PA:
                # Select two distinct nests
                choices = [k for k in range(NP) if k != i]
                m1, m2 = random.sample(choices, 2)
                r = random.random()
                candidate = []

                for j in range(N):
                    # Random dimension-wise discovery mask
                    if random.random() > PA:
                        value = nests[i][j] + r * (nests[m1][j] - nests[m2][j])
                    else:
                        value = nests[i][j]
                    candidate.append(value)

                candidate = enforce_bounds(candidate)
                candidate_fitness = objective(candidate)

                # Greedy replacement
                if candidate_fitness < fitness[i]:
                    nests[i] = candidate[:]
                    fitness[i] = candidate_fitness

        # ----------------------------------------------------
        # STEP C: Update global best solution
        # ----------------------------------------------------
        current_best_index = min(range(NP), key=lambda i: fitness[i])
        if fitness[current_best_index] < best_fitness:
            best_fitness = fitness[current_best_index]
            best_nest = nests[current_best_index][:]

        print("Iteration:", iteration, "| Best fitness:", format(best_fitness, ".10f"))

    return best_nest, best_fitness

# ============================================================
# 7. DISPLAY OPTIMIZATION RESULTS
# ============================================================
def main():
    best_offsets, best_fitness = cuckoo_search()
    print("\n" + "=" * 60)
    print("FINAL OPTIMIZATION RESULTS")
    print("=" * 60)
    print("Best fitness:", format(best_fitness, ".12f"))
    print("\nOptimized frequency offsets:")

    for i, offset in enumerate(best_offsets):
        print("Element", i + 1, ":", format(offset, ".6f"), "Hz")

    print("\nFrequency offsets in kHz:")
    for i, offset in enumerate(best_offsets):
        print("Element", i + 1, ":", format(offset / 1000.0, ".6f"), "kHz")

    print("\nOptimization completed.")

if __name__ == “__main__"
  main()

