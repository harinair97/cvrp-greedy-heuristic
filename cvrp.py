import numpy as np
import time
import matplotlib.pyplot as plt

# -----------------------------
# Greedy CVRP Algorithm
# -----------------------------
def nearest_neighbor_cvrp(distance_matrix, demands, vehicle_capacity, depot=0):
    n = len(demands)
    unvisited = set(range(1, n))
    routes = []

    while unvisited:
        route = [depot]
        current_load = 0
        current_node = depot

        while True:
            feasible_customers = [
                c for c in unvisited 
                if demands[c] + current_load <= vehicle_capacity
            ]
            if not feasible_customers:
                break
            
            nearest_customer = min(
                feasible_customers,
                key=lambda c: distance_matrix[current_node][c]
            )
            route.append(nearest_customer)
            current_load += demands[nearest_customer]
            current_node = nearest_customer
            unvisited.remove(nearest_customer)

        route.append(depot)
        routes.append(route)

    return routes

# -----------------------------
# Compute total route distance
# -----------------------------
def calculate_total_distance(routes, distance_matrix):
    total_distance = 0
    for route in routes:
        for i in range(len(route)-1):
            total_distance += distance_matrix[route[i]][route[i+1]]
    return total_distance

# -----------------------------
# Experimental Evaluation
# -----------------------------
customer_sizes = [10, 20, 50, 100, 200,500,1000]
vehicle_capacity = 50

runtimes_micro = []
total_distances = []

for n_customers in customer_sizes:
    coords = np.random.rand(n_customers+1, 2) * 100

    distance_matrix = np.zeros((n_customers+1, n_customers+1))
    for i in range(n_customers+1):
        for j in range(n_customers+1):
            distance_matrix[i][j] = np.linalg.norm(coords[i] - coords[j])

    demands = np.random.randint(1, 11, size=n_customers+1)
    demands[0] = 0

    start = time.perf_counter()
    routes = nearest_neighbor_cvrp(distance_matrix, demands, vehicle_capacity)
    end = time.perf_counter()

    runtime_us = (end - start) * 1_000_000  # convert sec → microseconds
    total_distance = calculate_total_distance(routes, distance_matrix)

    runtimes_micro.append(runtime_us)
    total_distances.append(total_distance)

    print(f"Customers: {n_customers}, Runtime: {runtime_us:.2f} µs, Total Distance: {total_distance:.2f}")

# -----------------------------
# Plot Results
# -----------------------------
plt.figure(figsize=(10,4))

# Runtime graph (microseconds)
plt.subplot(1,2,1)
plt.plot(customer_sizes, runtimes_micro, marker='o')
plt.title('Greedy CVRP Runtime (Microseconds)')
plt.xlabel('Number of Customers')
plt.ylabel('Runtime (µs)')
plt.grid(True)

# Total Distance graph
plt.subplot(1,2,2)
plt.plot(customer_sizes, total_distances, marker='o')
plt.title('Total Distance vs Customers')
plt.xlabel('Number of Customers')
plt.ylabel('Total Distance')
plt.grid(True)

plt.tight_layout()
plt.show()
