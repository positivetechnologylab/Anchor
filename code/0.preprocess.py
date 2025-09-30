import torch
from qiskit import transpile
from qiskit.circuit import Measure, Delay, Barrier
from qiskit.circuit.library.standard_gates import RZGate
from qiskit.converters import circuit_to_dag
from qiskit_aer import AerSimulator
from qiskit.circuit.random import random_circuit
import numpy as np
import random
import time
import pickle
import networkx as nx
import time
from qiskit.qasm2 import dumps

# Configuration Variables
TOTAL_SHOTS = 32000  # Total number of shots for quantum circuit simulation
DEFAULT_NUM_CIRCUITS_PER_COMBO = 9  # Default number of circuits per combination
DEFAULT_DEPTH_RANGE = (40, 100)  # Default depth range for random circuit generation
DEFAULT_MAX_OPERANDS = 2  # Default maximum number of operands for random gates
TRANSPILE_CIRCUIT_GENERATION_TIMES = 100  # Number of transpiled circuits to generate per combination
NOISE_MODEL_DATES = ['0327', '0328', '0329', '0330', '0331']  # Available noise model dates
BACKEND_NAMES = ["ibm_cairo", "ibm_hanoi", "ibm_algiers", "ibmq_mumbai", "ibmq_kolkata"]  # Available quantum backends
COUPLING_MAP = [  # Hardware coupling map defining qubit connectivity
    [6, 7], [17, 18],
    [0, 1], [1, 4], [4, 7], [7, 10], [10, 12], [12, 15], [15, 18], [18, 21], [21, 23],
    [1, 2], [2, 3], [12, 13], [13, 14], [23, 24], [24, 25],
    [3, 5], [5, 8], [8, 11], [11, 14], [14, 16], [16, 19], [19, 22], [22, 25], [25, 26],
    [8, 9], [19, 20]
]
# Main experiment configuration parameters
EXPERIMENT_NUM_CIRCUITS_PER_COMBO = 100  # Number of circuits per combination in main experiment
EXPERIMENT_NUM_QUBITS = 3  # Number of qubits for main experiment
EXPERIMENT_NUM_GATES = 15  # Number of gates for main experiment
EXPERIMENT_MAX_DEPTH = 100  # Maximum depth for main experiment

def generate_random_circuits(num_circuits_per_combo=DEFAULT_NUM_CIRCUITS_PER_COMBO, num_qubits=4, depth_range=DEFAULT_DEPTH_RANGE, max_operands=DEFAULT_MAX_OPERANDS):
    print("Start generating circuits......")
    circuits = []
    for depth in range(depth_range[0], depth_range[1] + 1):
        for _ in range(num_circuits_per_combo):
            qc = random_circuit(num_qubits, depth, max_operands=max_operands, measure=False)
            qc.measure_all()
            circuits.append(qc)
    circuits.sort(key=lambda x: (x.num_qubits, x.depth()))
    print(f"Finished generating {len(circuits)} circuits.")
    return circuits

def generate_random_connected_subgraph(G, num_nodes):
    if num_nodes > len(G):
        raise ValueError("Requested more nodes than available in the graph.")
    
    start_node = random.choice(list(G.nodes))
    subgraph_nodes = {start_node}
    
    while len(subgraph_nodes) < num_nodes:
        expand_node = random.choice(list(subgraph_nodes))
        neighbors = [n for n in G.neighbors(expand_node) if n not in subgraph_nodes]
        if not neighbors:
            continue
        new_node = random.choice(neighbors)
        subgraph_nodes.add(new_node)
    
    return list(subgraph_nodes)

def create_graph_from_coupling_map(coupling_map):
    G = nx.Graph()
    G.add_edges_from(coupling_map)
    return G

def generate_n_random_connected_subgraphs(num_nodes, num_subgraphs, coupling_map):
    coupling_list = list(set([(a, b) for a, b in coupling_map] + [(b, a) for (a, b) in coupling_map]))
    G = create_graph_from_coupling_map(coupling_list)
    res = [generate_random_connected_subgraph(G, num_nodes) for _ in range(num_subgraphs)]
    
    return res

def print_time(time_taken):
    hours, remainder = divmod(time_taken, 3600)
    minutes, seconds = divmod(remainder, 60)

    print(f"Time taken: {int(hours)} hours, {int(minutes)} minutes, {int(seconds)} seconds")
    
def get_mapping_from_transpiled_circuit(qc, transpiled_circuit):
    layout = transpiled_circuit._layout
    physical_bits = layout.initial_layout.get_physical_bits()
    mapping = []
    for index, qubit in physical_bits.items():
            try:
                quantum_register = qc.find_bit(qubit).registers[0][0]
            except:
                continue
            if quantum_register.name != 'ancilla':
                mapping.append(index)
                
    return mapping

def run_simulation(circuits, num_qubits, depth_range, num_circuits_per_combo):
    dates = NOISE_MODEL_DATES
    backends = BACKEND_NAMES
    coupling_map = COUPLING_MAP

    simulator = AerSimulator()
    sequences, labels = [], []
    sequences_all, labels_all = [], []
    start_time = time.time()
    early_start_time = start_time
    transpile_cir_gen_times = TRANSPILE_CIRCUIT_GENERATION_TIMES
    print(f"Start collecting transpiled sequences and tvd labels......")
    print(">>>>>>>>>>>>>>>>>>>>>>>>")
    previous_depth = depth_range[0]
    print(f"Running depth: {previous_depth}")
    total_depths_distribution = {}
    current_combo_idx = 0
    transpile_qasm_string= []
    
    for i, circuit in enumerate(circuits):
        if (current_combo_idx + 1) < num_circuits_per_combo + 1:
            print(f"Combo: {current_combo_idx + 1} / {num_circuits_per_combo}")
        current_depth = circuit.depth() - 1
        if current_depth != previous_depth:
            print(f"Finished processing depth: {previous_depth}")
            end_time = time.time()
            torch.save({'sequences': sequences, 'labels': labels}, f"onehot_{num_qubits}_{previous_depth}.pth")
            sequences, labels = [], []
            print(f"Saved data for depth {previous_depth} circuits")
            print_time(end_time - start_time)
            start_time = time.time()
            print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
            print(f"Running depth: {current_depth}")
            previous_depth = current_depth
            current_combo_idx = 0
    
        transpiled_circuit_ideal = transpile(circuit, simulator)
        simulation_result = simulator.run(transpiled_circuit_ideal, shots=TOTAL_SHOTS).result()
        ideal_counts = simulation_result.get_counts()

        date = random.choice(dates)
        noise_models = load_noise_models(f"./noise_models/noise_models_2024-{date}.pkl")
        
        rand_backend = np.random.choice(backends)
        chosen_noise_model = noise_models[rand_backend]
        
        basis_gates = chosen_noise_model.basis_gates
        backend_aer = AerSimulator(noise_model=chosen_noise_model,
                                coupling_map=coupling_map,
                                basis_gates=basis_gates)
        intermediate_depths_distribution = {}
        transpiled_to_train = []
        transpile_cirs_depths = set()
        duplicate_transpiled_circuit_num = 0
        for _ in range(transpile_cir_gen_times):
            transpiled_circuit_noise = transpile(circuit, backend_aer, coupling_map=coupling_map,
                                                basis_gates=basis_gates,
                                                optimization_level=3)
            qasm_representation = dumps(transpiled_circuit_noise)
            if qasm_representation not in transpile_qasm_string:
                transpile_qasm_string.append(qasm_representation)
                transpiled_to_train.append(transpiled_circuit_noise)
                transpile_cirs_depths.add(transpiled_circuit_noise.depth() - 1)
                total_depths_distribution[transpiled_circuit_noise.depth() - 1] = total_depths_distribution.get(transpiled_circuit_noise.depth() - 1, 0) + 1
                intermediate_depths_distribution[transpiled_circuit_noise.depth() - 1] = intermediate_depths_distribution.get(transpiled_circuit_noise.depth() - 1, 0) + 1
            else:
                duplicate_transpiled_circuit_num += 1
        transpile_cirs_depths = sorted(transpile_cirs_depths)
        print(f'Total depth numbers of transpiled circuits: {transpile_cirs_depths}')
        print(f'Total number of different transpiled circuits: {len(transpiled_to_train)}')
        print(f'Total duplicate transpiled circuits: {duplicate_transpiled_circuit_num}')
        print("=================================")

        for depth, count in intermediate_depths_distribution.items():
            print(f"Depth: {depth}, Count: {count}")

        for transpiled_cir in transpiled_to_train:
            input_data = get_input_data(transpiled_cir)
            sequences.append(torch.tensor(input_data, dtype=torch.float))
            sequences_all.append(torch.tensor(input_data, dtype=torch.float))
            
            result = simulator.run(transpiled_cir, shots=TOTAL_SHOTS, noise_model=chosen_noise_model).result()
            tvd = calculate_tvd(ideal_counts, result.get_counts(), TOTAL_SHOTS)
            labels.append(torch.tensor([tvd], dtype=torch.float)) 
            labels_all.append(torch.tensor([tvd], dtype=torch.float))
        current_combo_idx += 1
        print("---------------------------------")
        
    end_time = time.time()
    torch.save({'sequences': sequences_all, 'labels': labels_all}, f"onehot_{num_qubits}_all.pth")
    print_time(end_time - early_start_time)
    print("Saved all data")
    
    # plot
    from IPython.display import display
    import matplotlib.pyplot as plt

    %matplotlib inline
    depths = list(total_depths_distribution.keys())
    frequencies = [total_depths_distribution[depth] for depth in depths]

    # Creating the bar plot
    plt.figure(figsize=(10, 5))
    plt.bar(depths, frequencies, color='blue')
    plt.xlabel('Circuit Depth')
    plt.ylabel('Frequency')
    plt.title('Distribution of Circuit Depths')
    plt.xticks(depths)  # Ensure that all depth values are shown as x-ticks

    # Show the plot
    plt.show()
    plt.close()
    
def load_noise_models(filename):
    with open(filename, 'rb') as f:
        return pickle.load(f)
    
def calculate_tvd(ideal_counts, aggregated_counts, total_shots):
    ideal_probabilities = {key: count / total_shots for key, count in ideal_counts.items()}
    actual_probabilities = {key: count / total_shots for key, count in aggregated_counts.items()}
    
    outcomes = set(ideal_probabilities.keys()) | set(actual_probabilities.keys())
    tvd = sum(abs(ideal_probabilities.get(outcome, 0) - actual_probabilities.get(outcome, 0)) for outcome in outcomes) / 2
    return tvd
from qiskit.visualization.circuit_visualization import circuit_drawer

def get_input_data(transpiled_circuit):
    dag = circuit_to_dag(transpiled_circuit)
    num_qubits = len(transpiled_circuit.qubits)
    input_data = []
    
    for layer in dag.serial_layers():
        layer_data = [0] * num_qubits
        skip_layer = False 
        for node in layer['graph'].op_nodes():
            
            if isinstance(node.op, (Measure, Delay, Barrier, RZGate)):
                skip_layer = True
                break
            qubits_indices = [transpiled_circuit.find_bit(qarg).index for qarg in node.qargs]
            
            for idx in qubits_indices:
                layer_data[idx] = 1
                
        if not skip_layer:
            input_data.append(layer_data)
    return np.array(input_data)

num_circuits_per_combo = EXPERIMENT_NUM_CIRCUITS_PER_COMBO
num_qubits = EXPERIMENT_NUM_QUBITS
num_gates = EXPERIMENT_NUM_GATES
max_depth = EXPERIMENT_MAX_DEPTH
print(f"Start experiment on \n \t\tQubit numbers: {num_qubits}\n \t\tNumber of gates: {num_gates} \n \t\tNumber of circuits per combo: {num_circuits_per_combo}")

run_simulation(num_circuits_per_combo, num_qubits, max_depth, num_gates)

print(f"Finished running simulation for {num_qubits} qubits.")
print("---------------------------------")
