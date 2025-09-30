import torch
from qiskit import transpile
from qiskit.circuit import Measure, Delay, Barrier
from qiskit.circuit.library.standard_gates import RZGate
from qiskit.converters import circuit_to_dag
from qiskit_aer import AerSimulator
from qiskit import QuantumCircuit
import numpy as np
import random
import time
import pickle
import networkx as nx
from qiskit.qasm2 import dumps
import os
from numpy.linalg import LinAlgError

# Configuration Variables
TOTAL_SHOTS = 32000  # Total number of shots for quantum circuit simulation
DEFAULT_BASIS_GATES = ['x', 'cx', 'sx']  # Default basis gates for random circuit generation
NOISE_MODEL_DATES = ['0327', '0328', '0329', '0330', '0331']  # Available noise model dates
BACKEND_NAMES = ["ibm_cairo", "ibm_hanoi", "ibm_algiers", "ibmq_mumbai", "ibmq_kolkata"]  # Available quantum backends
COUPLING_MAP = [  # Hardware coupling map defining qubit connectivity
    [6, 7], [17, 18],
    [0, 1], [1, 4], [4, 7], [7, 10], [10, 12], [12, 15], [15, 18], [18, 21], [21, 23],
    [1, 2], [2, 3], [12, 13], [13, 14], [23, 24], [24, 25],
    [3, 5], [5, 8], [8, 11], [11, 14], [14, 16], [16, 19], [19, 22], [22, 25], [25, 26],
    [8, 9], [19, 20]
]
DEFAULT_OUTPUT_DATE = "0703"  # Default date string for output folder naming
SAVE_INTERVAL = 200  # Interval for saving intermediate data
TRANSPILE_OPTIMIZATION_LEVEL = 3  # Optimization level for transpilation
DEFAULT_CONFIGURATIONS = [[4, [35, 50]]]  # Default configurations for [num_qubits, gate_ranges]

def generate_custom_random_circuit(num_qubits, gates_num, basis_gates=None):
    if basis_gates is None:
        basis_gates = DEFAULT_BASIS_GATES
    qc = QuantumCircuit(num_qubits)
    gate_count = 0
    while gate_count < gates_num:
        gate = random.choice(basis_gates)
        if gate == 'cx' and num_qubits > 1:
            qargs = random.sample(range(num_qubits), 2)
            qc.cx(qargs[0], qargs[1])
        else:
            qarg = random.choice(range(num_qubits))
            getattr(qc, gate)(qarg)
        gate_count += 1
    qc.measure_all()
    return qc

def cal_basis_gates_num(transpiled_circuit):
    dag = circuit_to_dag(transpiled_circuit)
    num_basis_gates = 0
    for layer in dag.serial_layers():
        for node in layer['graph'].op_nodes():
            if not isinstance(node.op, (Measure, Delay, Barrier, RZGate)):
                num_basis_gates += 1
    return num_basis_gates

def create_graph_from_coupling_map(coupling_map):
    G = nx.Graph()
    G.add_edges_from(coupling_map)
    return G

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

def load_noise_models(filename):
    with open(filename, 'rb') as f:
        return pickle.load(f)
    
def calculate_tvd(ideal_counts, aggregated_counts, total_shots):
    ideal_probabilities = {key: count / total_shots for key, count in ideal_counts.items()}
    actual_probabilities = {key: count / total_shots for key, count in aggregated_counts.items()}
    
    outcomes = set(ideal_probabilities.keys()) | set(actual_probabilities.keys())
    tvd = sum(abs(ideal_probabilities.get(outcome, 0) - actual_probabilities.get(outcome, 0)) for outcome in outcomes) / 2
    return tvd

def get_input_data(transpiled_circuit):
    dag = circuit_to_dag(transpiled_circuit)
    input_data = []

    for layer in dag.serial_layers():
        layer_data = []
        skip_layer = False 
        for node in layer['graph'].op_nodes():
            
            if isinstance(node.op, (Measure, Delay, Barrier, RZGate)):
                skip_layer = True
                break
            
            qubits_indices = [transpiled_circuit.find_bit(qarg).index for qarg in node.qargs]
            
            if len(qubits_indices) == 1:
                layer_data.append((qubits_indices[0], 0))
            elif len(qubits_indices) == 2:
                layer_data.append((qubits_indices[0], qubits_indices[1]))
                
        if not skip_layer:
            input_data.append(layer_data)
    
    return input_data

def count_items_in_all_keys(total_dict):
    count = 0
    for key in total_dict:
        count += len(total_dict[key]['qasm_representations'])
    return count

def save_data_from_dict(total_dict, qubits_num, output_date=None):
    if output_date is None:
        output_date = DEFAULT_OUTPUT_DATE
    
    qubit_folder = os.path.join("ahhhhh", output_date, f"qubits_{qubits_num}")
    os.makedirs(qubit_folder, exist_ok=True)

    for key in total_dict:
        back_indices_new, sequences_new, labels_new = [], [], []
        back_indices = total_dict[key]['backend_index']
        transpiled_circuits = total_dict[key]['transpiled_circuits']
        labels = total_dict[key]['labels']
        for backend_index, transpiled_circuit, label in zip(back_indices, transpiled_circuits, labels):
            input_data = get_input_data(transpiled_circuit)
            back_indices_new.append(torch.tensor(backend_index, dtype=torch.uint8))
            sequences_new.append(torch.tensor(input_data, dtype=torch.uint8))
            labels_new.append(torch.tensor([label], dtype=torch.float)) 
        save_path = os.path.join(qubit_folder, f"{qubits_num}_{key}.pth")
        torch.save({'back_index': back_indices_new, 'sequences': sequences_new, 'labels': labels_new}, save_path)
    print("=============================================")

def make_hashable(data):
    if isinstance(data, list):
        return tuple(make_hashable(item) for item in data)
    if isinstance(data, dict):
        return tuple(sorted((key, make_hashable(value)) for key, value in data.items()))
    return data

def save_pairs(pairs, filename):
    with open(filename, 'wb') as f:
        pickle.dump(pairs, f)
        
def print_time(seconds):
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    seconds = seconds % 60
    print(f"Elapsed time: {int(hours)} hours, {int(minutes)} minutes, {seconds:.2f} seconds")


def run_simulation(num_circuits_per_combo, num_qubits, gen_gates_list, total_dict, output_date=None):
    if output_date is None:
        output_date = DEFAULT_OUTPUT_DATE
    
    dates = NOISE_MODEL_DATES
    backends = BACKEND_NAMES
    coupling_map = COUPLING_MAP
    
    qubit_folder = os.path.join("ahhhhh", output_date, f"qubits_{num_qubits}")
    os.makedirs(qubit_folder, exist_ok=True)

    simulator = AerSimulator()
    start_time = time.time()
    print(f"Start collecting transpiled sequences and tvd labels......")
    print(">>>>>>>>>>>>>>>>>>>>>>>>")
    pair_path = os.path.join(qubit_folder, f"index_qasm_pair_{num_qubits}.pkl")
    with open(pair_path, 'rb') as file:
        index_qasm_pair = pickle.load(file)

    for gate_num in gen_gates_list:
        print(f"Start processing gates number: {gate_num}")
        for cur_gate_num in range(num_circuits_per_combo):
            qc = generate_custom_random_circuit(num_qubits, gate_num)
            transpiled_circuit_ideal = transpile(qc, simulator)
            simulation_result = simulator.run(transpiled_circuit_ideal, shots=TOTAL_SHOTS).result()
            ideal_counts = simulation_result.get_counts()
            date = random.choice(dates)
            noise_models = load_noise_models(f"./noise_models/noise_models_2024-{date}.pkl")
            rand_backend_index = random.choice(range(len(backends)))
            rand_backend = backends[rand_backend_index]
            chosen_noise_model = noise_models[rand_backend]
            basis_gates = chosen_noise_model.basis_gates
            backend_aer = AerSimulator(noise_model=chosen_noise_model,
                                        coupling_map=coupling_map,
                                        basis_gates=basis_gates)
            try:
                transpiled_circuit_noise = transpile(qc, backend_aer, coupling_map=coupling_map,
                                                    basis_gates=basis_gates,
                                                    optimization_level=TRANSPILE_OPTIMIZATION_LEVEL)
            except LinAlgError as e:
                print(f"LinAlgError encountered: {e}. Skipping to next iteration.")
                continue
            basis_gates_num = cal_basis_gates_num(transpiled_circuit_noise)
            qasm_representation = dumps(transpiled_circuit_noise)
            if basis_gates_num == 0:
                continue
            
            input_data = get_input_data(transpiled_circuit_noise)
            input_data_tuple = make_hashable(input_data)
            pair = (input_data_tuple, rand_backend_index)
            
            if pair not in index_qasm_pair:
                index_qasm_pair.add(pair)
            
                if basis_gates_num not in total_dict:
                    total_dict[basis_gates_num] = {
                        'qasm_representations': [],
                        'backend_index': [],
                        'noise_models': [],
                        'transpiled_circuits': [],
                        'labels': []
                    }
                total_dict[basis_gates_num]['backend_index'].append(rand_backend_index)
                total_dict[basis_gates_num]['noise_models'].append(date)
                total_dict[basis_gates_num]['qasm_representations'].append(qasm_representation)
                total_dict[basis_gates_num]['transpiled_circuits'].append(transpiled_circuit_noise)
                
                result = backend_aer.run(transpiled_circuit_noise, shots=TOTAL_SHOTS, noise_model=chosen_noise_model).result()
                tvd = calculate_tvd(ideal_counts, result.get_counts(), TOTAL_SHOTS)
                total_dict[basis_gates_num]['labels'].append(tvd)
                print(f"Processing gates number before/after transpile: {gate_num} / {basis_gates_num}")
            else:
                print(f"Duplicate Circuit, gates number before/after transpile: {gate_num} / {basis_gates_num}")
            cur_time = time.time()
            if (cur_gate_num + 1) % SAVE_INTERVAL == 0:
                print("saving")
                file_path = os.path.join(qubit_folder, f"temp_data_qubits_{num_qubits}.pth")
                torch.save(total_dict, file_path)
                # save_data_from_dict(total_dict, num_qubits)
                save_pairs(index_qasm_pair, os.path.join(qubit_folder, f"index_qasm_pair_{num_qubits}.pkl"))
                print("Intemediate data updated")
                
    end_time = time.time()
    file_path = os.path.join(qubit_folder, f"total_data_qubits_{num_qubits}.pth")
    torch.save(total_dict, file_path)
    save_pairs(index_qasm_pair, os.path.join(qubit_folder, f"index_qasm_pair_{num_qubits}.pkl"))
    print_time(end_time - start_time)
    print(f"Saved data for {num_qubits} qubits and gate counts {gen_gates_list}.")

    return total_dict

# --------- MAIN ---------
configurations = DEFAULT_CONFIGURATIONS

print("Start experiment with custom configurations.")
print(">>>>>>>>>>>>>>>>>>>>>>>>")

num_circuits_per_combo = 2000
total_dict_path = os.path.join("ahhhhh", "0703", "qubits_4", "total_data_qubits_4.pth")
total_dict = torch.load(total_dict_path)
global_start_time = time.time()
for config in configurations:
    num_qubits = config[0]
    gen_gates_range = config[1]
    gen_gates_list = list(range(gen_gates_range[0], gen_gates_range[1] + 1))
    
    print(f"""Start experiment on \n \t\tQubit 
          numbers: {num_qubits}\n \t\tTarget 
          gates: {gen_gates_list} \n \t\tNumber 
          of circuits per combo: {num_circuits_per_combo}""")
    total_dict = run_simulation(num_circuits_per_combo, num_qubits, gen_gates_list, total_dict)
    # prepare training data from dict
    save_data_from_dict(total_dict, num_qubits)
    print(f"Finished running simulation for {num_qubits} qubits with gates {gen_gates_list}.")
    print("---------------------------------")