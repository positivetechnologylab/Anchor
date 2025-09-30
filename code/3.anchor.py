from qiskit import QuantumCircuit
import numpy as np
import time

from utils import *
from linear_prog import *

TOTAL_SHOTS = 32000

def optimize_with_retry(backend_aer, backend_CT_name, max_retries, CT_mappings, 
                        etvds_for_backends, tolerance, num_mappings, noise_models, 
                        etvd_stats, ml_models, num_qubits, date, logger):
    # backend_names =  ["ibm_cairo", "ibm_hanoi", "ibm_algiers", "ibmq_mumbai", "ibmq_kolkata"]
    attempts = 0
    
    ###### Filter with Number ########
    while attempts < max_retries:
        try:
            CT_LP_start = time.time()
            etvds_for_backends.clear()
            etvds_for_backends = {back_name: [] for back_name, _, _ in CT_mappings}
            iii = 0
            for back_name, qubit_subset, transpiled_circuit in CT_mappings:
                backend_index = backend_names.index(back_name)
                uncertainty = ml_models[backend_index].cal_confidence(transpiled_circuit)
                etvd = ml_models[backend_index].predict_tvd(transpiled_circuit)
                etvds_for_backends[back_name].append({'etvd': etvd, 'uncertainty': uncertainty, 'index': iii % num_mappings})
                iii += 1
                
            filter_num = num_mappings * 3 // 2
            sorted_etvds = sorted(etvds_for_backends[backend_CT_name], key=lambda x: x['uncertainty'])
            indices_to_keep = [entry['index'] for entry in sorted_etvds[:filter_num]]
            indices_to_keep.sort()
            
            etvds_for_backends_filterd = {back_name: [] for back_name, _, _ in CT_mappings}
            for backend in etvds_for_backends.keys():
                etvds_for_backends_filterd[backend] = [etvds_for_backends[backend][i]['etvd'] for i in indices_to_keep if i < len(etvds_for_backends[backend])]
            
            CT_mappings = [mapping for i, mapping in enumerate(CT_mappings) if i % num_mappings in indices_to_keep]

            CT_opt_backend = OptBackend("CT", backend_CT_name, CT_mappings, {}, etvds_for_backends_filterd)
            shot_distributions_CT = optimize_shot_distribution_CT(etvds_for_backends_filterd, backend_CT_name, tolerance)
            # for ii, shot_dist in enumerate(shot_distributions_CT[backend_CT_name]):
            #     if shot_dist > 0:
            #         print(f"etvd: {etvds_for_backends_filterd[backend_CT_name][ii]}, shots: {shot_dist}")

            CT_opt_backend.shot_distributions = shot_distributions_CT
            CT_etvd = np.sum(np.array(etvds_for_backends_filterd[backend_CT_name]) * shot_distributions_CT[backend_CT_name])
            CT_LP_end = time.time()
            logger.info(f"Linear Prgrammer Time: {CT_LP_end - CT_LP_start}")
            etvd_stats["CT"].append(CT_etvd)
            break

        except OptimizationFailedError:
            print(f"xx Optimization failed. Retrying... Attempt {attempts}/{max_retries} xx")
            CT_mappings = CT_mapping_gen(backend_aer, num_mappings, qc, 
                                         backend_names, rand, coupling_map, basis_gates, num_qubits, logger)
            attempts += 1

    return CT_opt_backend, CT_etvd

"""/**********************************
                  MAIN
**************************************/"""
if __name__ == "__main__":
    coupling_map = [
        [6, 7], [17, 18],
        [0, 1], [1, 4], [4, 7], [7, 10], [10, 12], [12, 15], [15, 18], [18, 21], [21, 23],
        [1, 2], [2, 3], [12, 13], [13, 14], [23, 24], [24, 25],
        [3, 5], [5, 8], [8, 11], [11, 14], [14, 16], [16, 19], [19, 22], [22, 25], [25, 26],
        [8, 9], [19, 20]
    ]

    filenames = ["qpe_n9", "ising_n10"]
    for filename in filenames:
        save_path = f"./shan/{filename}/"
        os.makedirs(save_path, exist_ok=True)
        logger = setup_logging(save_path)
        
        num_qubits = int(re.search(r'n(\d+)', filename).group(1))
        logger.info("Circuit Name: " + filename)
        logger.info(f"Number of qubits: {num_qubits}")
        print(f"Number of qubits: {num_qubits}")
    
        num_mappings = 12
        max_retries = 100
        tolerance = 0.1
        rand = False
        num_runs = 100
        
        dates = ['0327', '0328', '0329', '0330', '0331']
        rand_date = random.choice(dates)
        noise_models = load_noise_models(f"./noise_models/noise_models_2024-{rand_date}.pkl")
        rand_str = "randomized" if rand else "non-randomized"

        backend_names =  ["ibm_cairo", "ibm_hanoi", "ibm_algiers", "ibmq_mumbai", "ibmq_kolkata"]
        num_backends = len(backend_names)
        qasm_string = f'{filename}.qasm'
        qc_path = os.path.join('.', 'QASMBench-master', 'small', filename, qasm_string)
        qc = QuantumCircuit.from_qasm_file(qc_path)
        rf_classes = []

        for backend_index in range(len(backend_names)):
            file_path = os.path.join('rf_models_large', f'qubit_{num_qubits}', f'backend_{backend_index}.pkl')
            
            if os.path.exists(file_path):
                rf_class = load_random_forest_class(file_path)
                rf_classes.append(rf_class)
            else:
                raise FileNotFoundError(f"Model, scaler, or max_length file not found for backend index {backend_index}")

        # Base distribution without noise for TVD calculation
        simulator = AerSimulator()
        simulation_result = simulator.run(qc, shots=TOTAL_SHOTS).result()
        ideal_counts = simulation_result.get_counts()

        """/**********************************
                    EXPERIMENT
        **************************************/"""
        # Plot 1
        real_stats = {
            "HTVD": [],
            "CT": [],
            "RM": []
        }
        
        predict_stats = {
            "HTVD": [],
            "CT": [],
            "RM": []
        }

        for _ in range(num_runs):
            # print(f"Running experiment {_ + 1}...")
            logger.info(f"Running experiment {_ + 1}...")
            rand_backend_index = random.choice(range(len(backend_names)))
            rf_obj = rf_classes[rand_backend_index]
            chosen_backend_name = backend_names[rand_backend_index]
            # print(f"Chosen backend: {chosen_backend_name}")
            logger.info(f"Chosen backend: {chosen_backend_name}")
            chosen_noise_model = noise_models[chosen_backend_name]
            basis_gates = chosen_noise_model.basis_gates
            
            backend_aer = AerSimulator(noise_model=chosen_noise_model,
                                coupling_map=coupling_map,
                                basis_gates=basis_gates)

            # HTVD
            HTIME_start = time.time()
            HTVD_transpiled_circuit = transpile(qc,
                                                backend_aer,
                                                coupling_map=coupling_map,
                                                basis_gates=basis_gates,
                                                seed_transpiler=int(time.time()),
                                                optimization_level=3)
            HTVD_result = simulator.run(HTVD_transpiled_circuit, 
                                        shots=TOTAL_SHOTS, 
                                        noise_model=chosen_noise_model).result()
            HTVD_tvd = calculate_tvd(ideal_counts, HTVD_result.get_counts(), TOTAL_SHOTS)
            HTIME_end = time.time()
            
            etvd_HTVD = rf_obj.predict_tvd(HTVD_transpiled_circuit)
            real_stats['HTVD'].append(HTVD_tvd)
            predict_stats["HTVD"].append(etvd_HTVD)
            
            logger.info(f"------------------- Expected HTVD: {etvd_HTVD}")
            logger.info(f">>>>>>>>>>>>>>>>>>>   Real   HTVD: {HTVD_tvd}")
            logger.info(f"HTVD Time: {HTIME_end - HTIME_start}")

            # CT
            CTTIME_start = time.time()
            CT_mappings = CT_mapping_gen(backend_aer, num_mappings, 
                                        qc, backend_names, rand, coupling_map, basis_gates, num_qubits, logger)
            etvds_for_backends = {back_name: [] for back_name, _, _ in CT_mappings}
            CT_opt_backend, etvd_CT = optimize_with_retry(backend_aer, chosen_backend_name, max_retries, 
                                                CT_mappings, etvds_for_backends, tolerance, 
                                                num_mappings, noise_models, predict_stats, rf_classes, num_qubits, rand_date, logger)
            CT_mappings_own = []
            for back_name, qubit_subset, transpiled_circuit in CT_opt_backend.get_mappings():
                if back_name == chosen_backend_name:
                    CT_mappings_own.append(qubit_subset)
            CT_tvd = TVD_simulation(CT_opt_backend, ideal_counts, TOTAL_SHOTS, chosen_noise_model)
            CTTIME_end = time.time()
            real_stats['CT'].append(CT_tvd)
            
            logger.info(f"------------------- Expected CTTVD: {etvd_CT}")
            logger.info(f">>>>>>>>>>>>>>>>>>>   Real   CTTVD: {CT_tvd}")
            logger.info(f"CT Time: {CTTIME_end - CTTIME_start}")
            
            # RM
            conneted_mappings = generate_n_random_connected_subgraphs(num_qubits, num_mappings, coupling_map)
            RM_mapping = random.choice(conneted_mappings)
            
            RMTIME_start = time.time()
            RM_transpiled_circuit = transpile(qc,
                                            backend_aer,
                                            coupling_map=coupling_map,
                                            basis_gates=basis_gates, 
                                            seed_transpiler=int(time.time()),
                                            initial_layout=RM_mapping
                                            )
            RM_result = simulator.run(RM_transpiled_circuit, 
                                    shots=TOTAL_SHOTS, 
                                    noise_model=chosen_noise_model).result()
            RM_tvd = calculate_tvd(ideal_counts, RM_result.get_counts(), TOTAL_SHOTS)
            RMTIME_end = time.time()

            # etvd_RM = rf_obj.predict_tvd(RM_transpiled_circuit)
            # predict_stats["RM"].append(etvd_RM)
            real_stats["RM"].append(RM_tvd)
            
            # logger.info(f"------------------- Expected RMTVD: {etvd_RM}")
            logger.info(f">>>>>>>>>>>>>>>>>>>   Real   RMTVD: {RM_tvd}")
            logger.info(f"RM Time: {RMTIME_end - RMTIME_start}")
            
            # Equal Distribution(ED)
            EDTIME_start = time.time()
            ED_results = []
            for backend_name in backend_names:
                chosen_noise_model = noise_models[backend_name]
                basis_gates = chosen_noise_model.basis_gates
                
                backend_aer = AerSimulator(noise_model=chosen_noise_model,
                                            coupling_map=coupling_map,
                                            basis_gates=basis_gates)
                ED_transpiled_circuit = transpile(qc,
                                            backend_aer,
                                            coupling_map=coupling_map,
                                            basis_gates=basis_gates,
                                            seed_transpiler=int(time.time()),
                                            optimization_level=3)
                results = simulator.run(ED_transpiled_circuit, 
                                        shots=TOTAL_SHOTS/num_backends, 
                                        noise_model=chosen_noise_model).result()
                ED_results.append(results.get_counts())
                
            combined_results = {}
            for result in ED_results:
                for key, value in result.items():
                    if key in combined_results:
                        combined_results[key] += value
                    else:
                        combined_results[key] = value
            ED_tvd = calculate_tvd(ideal_counts, combined_results, TOTAL_SHOTS)
            EDTIME_end = time.time()
            
            logger.info(f">>>>>>>>>>>>>>>>>>>   Real   EDTVD: {ED_tvd}")
            logger.info(f"ED Time: {RMTIME_end - RMTIME_start}")
            
            logger.info("\n")