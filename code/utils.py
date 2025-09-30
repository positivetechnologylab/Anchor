from math import exp
from qiskit_aer.noise import NoiseModel
from qiskit_aer import AerSimulator
from qiskit import transpile
import networkx as nx
import random
import re
import pickle
import argparse
from linear_prog import *
from qiskit_ibm_provider import IBMProvider
from qiskit.converters import circuit_to_dag
from qiskit.circuit import Measure, Delay, Barrier
from qiskit.circuit.library import XGate, CXGate, SXGate
from qiskit.circuit.library.standard_gates import RZGate
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import torch
import time
import os
import logging

# Configuration Variables
DEFAULT_TOTAL_SHOTS = 32000  # Default total shots for quantum circuit simulation
DEFAULT_NOISE_MODEL_PATH_PATTERN = "../noise_models/noise_models_2024-{}.pkl"  # Default path pattern for noise models
DEFAULT_ESP_THRESHOLD = 0.0005  # Threshold below which ESP is set to 0
DEFAULT_PADDING_VALUE = (0, 0)  # Default padding value for sequences
DEFAULT_OUTLIER_THRESHOLD = 0.04  # Default threshold for outlier detection
DEFAULT_LOG_LEVEL = logging.INFO  # Default logging level
DEFAULT_LOG_FORMAT = '%(asctime)s - %(levelname)s - %(message)s'  # Default log format

# Random Forest Configuration for machine learning
RF_DEFAULT_CONFIG = {
    'n_estimators': 100,        # Number of trees in the forest
    'max_depth': 10,            # Maximum depth of the trees
    'min_samples_split': 2,     # Minimum number of samples required to split an internal node
    'min_samples_leaf': 1,      # Minimum number of samples required to be at a leaf node
    'max_features': 'sqrt',     # Number of features to consider when looking for the best split
    'bootstrap': True,          # Whether bootstrap samples are used when building trees
    'random_state': 42          # Random state for reproducibility
}

# Circuit transpilation configuration
TRANSPILE_CONFIG = {
    'routing_methods': ['basic', 'lookahead', 'stochastic', 'sabre'],  # Available routing methods
    'optimization_levels': [0, 1, 2, 3],  # Available optimization levels
    'default_optimization_level': 3,  # Default optimization level
    'max_transpilation_attempts': 10  # Maximum attempts for successful transpilation
}

class OptBackend:
    def __init__(self, type, backend_name, mappings, shot_distributions, esps_for_backends):
        self.type = type
        self.backend_name = backend_name
        self.mappings = mappings
        self.shot_distributions = shot_distributions
        self.esps_for_backends = esps_for_backends 
    
    def get_backend_name(self):
        return self.get_backend_name

    def get_mappings(self):
        return self.mappings
    
    def get_shot_distributions(self):
        return self.shot_distributions
    
    def get_type(self):
        return self.type
    
    def print_all_shot_distributions(self):
        print(f"Optimization type: {self.type}")
        print(f"All shot distributions for {self.backend_name}:")
        for backend in self.shot_distributions.keys():
            formatted_distribution = ", ".join(f"{shots:.2f}" for shots in self.shot_distributions[backend])
            print(f"{backend}:\n[ {formatted_distribution} ]")
            
            esps = self.esps_for_backends[backend]
            fractions = self.shot_distributions[backend]
            sum_all = 0
            
            for esp, fraction in zip(esps, fractions):
                product = esp * fraction
                sum_all += product
            
            print(f"Sum of ESPs: {sum_all:.30f}\n")

"""/************************************
               Utils
************************************/"""

def parse_filename(filename):
    pattern = re.compile(r"^(.*?)_n(\d+)\.qasm$")
    match = pattern.match(filename)

    if match:
        number = int(match.group(2))
        return number
    else:
        raise ValueError("Invalid Filename. Expected Format: <base_name>_n<number>.qasm")

def get_args():
    parser = argparse.ArgumentParser(description='Run experiments for Catalyst')
    parser.add_argument('filename', type=str, help='Input file name')
    parser.add_argument('--mappings', type=int, default=15, help='Number of qubits')
    parser.add_argument('--retry', type=int, default=30, help='Number of retries for optimization')
    parser.add_argument('--tol', type=float, default=0.05, help='Tolerance for optimization')
    parser.add_argument('--rand', type=bool, default=False, help='Randomize optimization level')
    parser.add_argument('--num_runs', type=int, default=20, help='Number of runs')
    parser.add_argument('--noise_models', type=str, default='0328', help='Path to noise models')
    args = parser.parse_args()
    filename = args.filename
    num_qubits = parse_filename(filename)
    num_mappings = args.mappings
    max_retries = args.retry
    tolerance = args.tol
    rand = args.rand
    num_runs = args.num_runs
    noise_models_path = args.noise_models
    noise_models = load_noise_models(f"../noise_models/noise_models_2024-{noise_models_path}.pkl")
    # noise_models = load_noise_models(f"noise_models/noise_models_2024-{noise_models_path}.pkl")
    
    return filename, num_qubits, num_mappings, max_retries, tolerance, rand, num_runs, noise_models
    
"""/************************************
               Math
************************************/"""

def get_t1_t2(backend_name, transpiled_circuit):
    qubit_indices = transpiled_circuit.qubits
    t1_times = []
    t2_times = []
    
    for qubit in qubit_indices:
        provider = IBMProvider()
        backend = provider.get_backend(backend_name)
        properties = backend.properties()
        qubit_idx = transpiled_circuit.qubits.index(qubit)
        qubit_properties = properties.qubit_property(qubit_idx)
        t1 = qubit_properties.get('T1', [None])[0]
        t2 = qubit_properties.get('T2', [None])[0]
        if t1 is not None:
            t1_times.append(t1)
        if t2 is not None:
            t2_times.append(t2)
    
    min_t1 = min(t1_times)
    min_t2 = min(t2_times)
    return min_t1, min_t2

def calculate_esp(backend_name, transpiled_circuit, noise_models):
    esp = 1.0
    noise_model = noise_models[backend_name]
    
    # Gate error
    for gate, qargs, _ in transpiled_circuit.data:
        qubits_indices = [transpiled_circuit.find_bit(qarg).index for qarg in qargs]
        
        gate_name = gate.name
        if gate_name in noise_model.basis_gates:
            try:
                quantum_error = noise_model._local_quantum_errors[gate_name].get(tuple(sorted(qubits_indices)))
                if quantum_error:
                    gate_error = 1 - quantum_error.probabilities[0]
                    esp *= (1 - gate_error)
            except KeyError:
                continue
    if esp < 0.0005:
        esp = 0
    return esp

def distribute_shots(opt_shots, TOTAL_SHOTS):
    fractional_shots = [shot_fraction * TOTAL_SHOTS for shot_fraction in opt_shots]
    remainders = [frac - int(frac) for frac in fractional_shots]

    sorted_indices = sorted(range(len(remainders)), key=lambda i: remainders[i], reverse=True)

    actual_shots = [int(fractional_shots[i]) for i in range(len(fractional_shots))]
    extra_shots = TOTAL_SHOTS - sum(actual_shots)
    for i in range(extra_shots):
        actual_shots[sorted_indices[i]] += 1

    assert sum(actual_shots) == TOTAL_SHOTS, "Shots distributed with ERROR."
    # print(f"Shots distributed succesfully: {sum(actual_shots)}")
    return actual_shots

def aggregate_counts(counts_list, TOTAL_SHOTS):
    aggregated_counts = {}
    for counts in counts_list:
        for key, value in counts.items():
            if key in aggregated_counts:
                aggregated_counts[key] += value
            else:
                aggregated_counts[key] = value
    assert sum(aggregated_counts.values()) == TOTAL_SHOTS, "Aggregated counts with ERROR."
    return aggregated_counts
    

def calculate_tvd(ideal_counts, aggregated_counts, total_shots):
    # Sort counts
    # sorted_ideal_counts = dict(sorted(ideal_counts.items()))
    # sorted_aggregated_counts = dict(sorted(aggregated_counts.items()))
    
    # Calculate probabilities
    ideal_probabilities = {key: count / total_shots for key, count in ideal_counts.items()}
    actual_probabilities = {key: count / total_shots for key, count in aggregated_counts.items()}
    
    # Combine all outcomes from both dictionaries
    outcomes = set(ideal_probabilities.keys()) | set(actual_probabilities.keys())
    
    # Calculate TVD
    tvd = sum(abs(ideal_probabilities.get(outcome, 0) - actual_probabilities.get(outcome, 0)) for outcome in outcomes) / 2
    return tvd

"""/************************************
            Machine Learning
************************************/"""

import sys

class RandomForestClass:
    def __init__(self, model, scaler, max_length):
        self.model = model
        self.scaler = scaler
        self.max_length = max_length
    
    def predict_tvd(self, transpiled_circuit):
        # save_path = 'transpiled_circuit_1.pkl'
        sequence = get_input_data(transpiled_circuit)
        sequence = pad_sequences(sequence, max_length=self.max_length, padding_value=(0, 0))
        sequence = sequence.numpy().reshape(1, -1)
        
        # with open(save_path, 'wb') as f:
        #     pickle.dump(sequence, f)

        sequence = self.scaler.transform(sequence)

        predicted = self.model.predict(sequence)
        # print(f"Predicted TVD: {predicted[0]}")
        
        return predicted[0]
    
    def cal_confidence(self, transpiled_circuit):
        sequence = get_input_data(transpiled_circuit)
        sequence = pad_sequences(sequence, max_length=self.max_length, padding_value=(0, 0))
        sequence = sequence.numpy().reshape(1, -1)
        sequence = self.scaler.transform(sequence)
        temp = [dt.predict(sequence) for dt in self.model.estimators_]
        var = np.var(temp)
        return var
        
def load_random_forest_class(filename):
    with open(filename, 'rb') as file:
        data = pickle.load(file)
    # print(f"RandomForestClass loaded from {filename}")
    return RandomForestClass(data['model'], data['scaler'], data['max_length'])

def deep_flatten(nested_list):
    if isinstance(nested_list, torch.Tensor):
        if nested_list.dim() > 1:
            for item in nested_list:
                yield from deep_flatten(item)
        else:
            for item in nested_list.tolist():
                yield item
    elif isinstance(nested_list, (list, tuple)):
        for item in nested_list:
            yield from deep_flatten(item)
    else:
        yield nested_list

def pad_sequences(sequences, max_length, padding_value=(0, 0)):
    pad_length = max_length - len(sequences)
    
    if pad_length > 0:
        sequences += [padding_value] * pad_length
    
    padded_tensor = torch.tensor(sequences, dtype=torch.float32)
    return padded_tensor

def preprocess_data(sequences, labels, max_length, scaler=None):
    padded_sequences = pad_sequences(sequences, max_length, padding_value=(0, 0))
    X_padded = padded_sequences.numpy()
    y = np.array(labels)
    X_flattened = X_padded.reshape((X_padded.shape[0], -1))
    
    if scaler is None:
        scaler = StandardScaler()
        X_normalized = scaler.fit_transform(X_flattened)
    else:
        X_normalized = scaler.transform(X_flattened)

    return X_normalized, y, scaler

def load_model_scaler_maxlength(filename):
    with open(filename, 'rb') as file:
        data = pickle.load(file)
    model = data['model']
    scaler = data['scaler']
    max_length = data['max_length']
    print(f"Model, scaler, and max length loaded from {filename}")
    return model, scaler, max_length

def get_input_data(transpiled_circuit):
    dag = circuit_to_dag(transpiled_circuit)
    input_data = []

    for layer in dag.serial_layers():
        layer_data = []
        for node in layer['graph'].op_nodes():
            if not isinstance(node.op, (XGate, CXGate, SXGate)):
                continue
            
            qubits_indices = [transpiled_circuit.find_bit(qarg).index for qarg in node.qargs]
            
            if len(qubits_indices) == 1:
                layer_data.append((qubits_indices[0], 0))
            elif len(qubits_indices) == 2:
                layer_data.append((qubits_indices[0], qubits_indices[1]))

        if layer_data:
            input_data.append(layer_data)
            
    flattened_input_data = [item for sublist in input_data for item in sublist]
    
    return flattened_input_data

"""/************************************
            Noise Model
************************************/"""

def get_noise_model_for_backend(backend):
    noise_model = NoiseModel.from_backend(backend)
    return noise_model

def load_noise_models(filename):
    with open(filename, 'rb') as f:
        noise_models_data = pickle.load(f)
    return noise_models_data

def print_noise_model_info(provider, backend_name):
    backend = provider.get_backend(backend_name)
    properties = backend.properties()
    print(f"Last update date of the noise model for {backend.name}: {properties.last_update_date}")

"""/************************************
 Graph Generation Using Random Walking
************************************/"""

def create_graph_from_coupling_map(coupling_map):
    G = nx.Graph()
    G.add_edges_from(coupling_map)
    return G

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

def generate_n_random_connected_subgraphs(num_nodes, num_subgraphs, coupling_map):
    
    coupling_list = list(set([(a, b) for a, b in coupling_map] + [(b, a) for (a, b) in coupling_map]))
    G = create_graph_from_coupling_map(coupling_list)
    res = [generate_random_connected_subgraph(G, num_nodes) for _ in range(num_subgraphs)]
    
    return res

"""/************************************
            CT Mapping
************************************/"""
    
def CT_mapping_gen(backend_aer, num_mappings, qc, backend_names, rand, coupling_map, basis_gates, num_qubits, logger):
    # routing_methods = ['basic', 'lookahead', 'stochastic', 'sabre']
    CT_mapping_gen_start = time.time()
    CT_mappings = []
    half_num_mappings = num_mappings // 2
    
    for backend_name in backend_names:
        existing_mappings = set()
        duplicate_mappings = 0
        
        while len(existing_mappings) < half_num_mappings:
            if rand:
                optimization_level = random.choice([2, 3])
            else:
                optimization_level = 3
            
            transpiled_circuit = transpile(qc,
                                           backend_aer,
                                           coupling_map=coupling_map,
                                           basis_gates=basis_gates,
                                           optimization_level=optimization_level,
                                           seed_transpiler=int(time.time_ns())
                                        )
                                        #    seed_transpiler=seed,
                                        #    routing_method=routing_method)
            
            mapping = get_mapping_from_transpiled_circuit(qc, transpiled_circuit)
            mapping_tuple = tuple(mapping)
            transpiled_circuit_qasm = transpiled_circuit.qasm()
            if transpiled_circuit_qasm not in existing_mappings:
                CT_mappings.append((backend_name, mapping_tuple, transpiled_circuit))
                existing_mappings.add(transpiled_circuit_qasm)
            else:
                duplicate_mappings += 1
                
            if duplicate_mappings >= 5:
                break
        
        if len(existing_mappings) < num_mappings:
            remaining_mappings = num_mappings - len(existing_mappings)
            connected_mappings = generate_n_random_connected_subgraphs(num_qubits, remaining_mappings, coupling_map)
            for mapping in connected_mappings:
                transpiled_circuit = transpile(qc,
                                               backend_aer,
                                               coupling_map=coupling_map,
                                               basis_gates=basis_gates,
                                               optimization_level=3,
                                               seed_transpiler=int(time.time_ns()),
                                               initial_layout=mapping
                                               )
                mapping_tuple = tuple(mapping)
                CT_mappings.append((backend_name, mapping_tuple, transpiled_circuit))
    logger.info(f"CT Mapping Generation Time: {time.time() - CT_mapping_gen_start}")
    return CT_mappings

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

def filter_mappings(esps_for_backends, backend_CT_name, CT_mappings, num_backends):
    num_mappings = len(esps_for_backends[backend_CT_name])
    indices_to_remove = set()
    for backend, esps in esps_for_backends.items():
        indices_to_remove.update([i for i, esp in enumerate(esps) if esp == 0])

    indices_to_remove = sorted(indices_to_remove, reverse=True)

    for backend in esps_for_backends.keys():
        for index in indices_to_remove:
            esps_for_backends[backend].pop(index)

    left_over = 0
    for _ in range(num_backends):
        for index in indices_to_remove:
            CT_mappings.pop(left_over + index)
        left_over += num_mappings - len(indices_to_remove)
        
    if len(esps_for_backends[backend_CT_name]) == 0:
        raise OptimizationFailedError("No ESPs for target backend")
    
    return esps_for_backends    

"""/************************************
            Run Simulation
************************************/"""

def TVD_simulation(opt_backend, ideal_counts, TOTAL_SHOTS, noise_model):
    backend_name = opt_backend.backend_name
    shots = opt_backend.shot_distributions[backend_name]
    CT_mappings = opt_backend.get_mappings()
    # mappings = [inner_list[1] for inner_list in CT_mappings if inner_list]
    # transpiled_circuits = [inner_list[2] for inner_list in CT_mappings if inner_list]
    mappings = [inner_list[1] for inner_list in CT_mappings if inner_list[0] == backend_name]
    transpiled_circuits = [inner_list[2] for inner_list in CT_mappings if inner_list[0] == backend_name]
    simulator = AerSimulator()

    actual_shots = distribute_shots(shots, TOTAL_SHOTS)
    results = []
    print(f"Actual_shots {actual_shots}...")
    # print(f"mappings {mappings} and actual_shots {actual_shots}...")
    for mapping, transpiled_circuit, shots in zip(mappings, transpiled_circuits, actual_shots):
        if shots > 0:
            # print(f"mapping {mapping} and shots {shots}...")
            result = simulator.run(transpiled_circuit, 
                                   shots=shots, 
                                   noise_model=noise_model).result()
            results.append(result)

    result_list = [result.get_counts() for result in results]
    aggregated_counts = aggregate_counts(result_list, TOTAL_SHOTS)
    tvd = calculate_tvd(ideal_counts, aggregated_counts, TOTAL_SHOTS)
    return tvd

"""/************************************
                Logging
************************************/"""

def setup_logging(save_path):
    log_file = os.path.join(save_path, 'results.txt')

    if os.path.exists(log_file):
        open(log_file, 'w').close() 

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(message)s') 
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    verbose_loggers = [
        'qiskit.passmanager.base_tasks',
        'qiskit.transpiler',
        'qiskit.compiler.transpiler'
    ]
    for log in verbose_loggers:
        logging.getLogger(log).setLevel(logging.WARNING)

    return logger