import os
import pandas as pd

# Configuration Variables
# Circuit name to acronym mapping
CIRCUIT_ACRONYMS = {
    'basis_change_n3': 'BC',
    'fredkin_n3': 'FRD',
    'linearsolver_n3': 'LNS',
    'qaoa_n3': 'QAOA',
    'teleportation_n3': 'TEL',
    'toffoli_n3': 'TOF',
    'adder_n4': 'ADD',
    'bell_n4': 'BELL',
    'cat_state_n4': 'CAT',
    'hs4_n4': 'HS4',
    'inverseqft_n4': 'IQFT',
    'qft_n4': 'QFT',
    'variational_n4': 'VAR',
    'vqe_n4': 'VQE',
    'lpn_n5': 'LPN',
    'qec_en_n5': 'QEC',
    'simon_n6': 'SIM',
    'qaoa_n6': 'QAOA6',
    'qpe_n9': 'QPE',
    'ising_n10': 'ISNG',
}

# Define the desired order of acronyms for output
DESIRED_ACRONYM_ORDER = ['BC', 'FRD', 'LNS', 'QAOA', 'TEL', 'TOF', 'ADD', 'BELL', 'CAT', 'HS4', 
                         'IQFT', 'QFT', 'VAR', 'VQE', 'LPN', 'QEC', 'SIM', 'QAOA6', 'QPE', 'ISNG']

# Input/Output Configuration
INPUT_FILENAME = 'results_analyzed.txt'  # Input filename to search for
OUTPUT_CSV_PATH = 'all.csv'  # Output CSV file path
BASE_DIRECTORY = '.'  # Base directory to search in

# Define the function to parse a single results_analyzed.txt file
def parse_results_analyzed(file_path):
    metrics = {}
    with open(file_path, 'r') as file:
        lines = file.readlines()
        for line in lines:
            if "Real HTVD" in line:
                metrics['OptiMap Mean'] = float(line.split('Mean=')[1].split(',')[0])
                metrics['OptiMap STD'] = float(line.split('Std Dev=')[1])
            elif "Real CTTVD" in line:
                metrics['Anchor Mean'] = float(line.split('Mean=')[1].split(',')[0])
                metrics['Anchor STD'] = float(line.split('Std Dev=')[1])
            elif "Real RMTVD" in line:
                metrics['RandMap TVD Mean'] = float(line.split('Mean=')[1].split(',')[0])
                metrics['RandMap TVD STD'] = float(line.split('Std Dev=')[1])
            elif "Real EDTVD" in line:
                metrics['EqualDist TVD Mean'] = float(line.split('Mean=')[1].split(',')[0])
                metrics['EqualDist TVD STD'] = float(line.split('Std Dev=')[1])
    return metrics

# def parse_results_analyzed(file_path):
#     metrics = {}
#     with open(file_path, 'r') as file:
#         lines = file.readlines()
#         for line in lines:
#             if "Real CTTVD" in line:
#                 metrics['Anchor Mean'] = float(line.split('Mean=')[1].split(',')[0])
#     return metrics

# Define the function to parse all results_analyzed.txt files in the directory structure
def parse_all_results(base_dir=None, acronyms=None):
    if base_dir is None:
        base_dir = BASE_DIRECTORY
    if acronyms is None:
        acronyms = CIRCUIT_ACRONYMS
    
    data = []
    for subdir, _, files in os.walk(base_dir):
        folder_name = os.path.basename(subdir)
        if INPUT_FILENAME in files and folder_name in acronyms:
            file_path = os.path.join(subdir, INPUT_FILENAME)
            metrics = parse_results_analyzed(file_path)
            circuit_name = acronyms[folder_name]
            row = {'Circuit Name': circuit_name, **metrics}
            data.append(row)
    return data

# Define the base directory (assuming the script is run in the directory containing the subfolders)
base_dir = BASE_DIRECTORY

# Parse all results and create a DataFrame
results = parse_all_results(base_dir, CIRCUIT_ACRONYMS)
df = pd.DataFrame(results)

# Sort the DataFrame by the desired order of acronyms
df['Order'] = df['Circuit Name'].apply(lambda x: DESIRED_ACRONYM_ORDER.index(x) if x in DESIRED_ACRONYM_ORDER else len(DESIRED_ACRONYM_ORDER))
df = df.sort_values(by='Order').drop(columns=['Order'])
# df = df.drop(columns=['Circuit Name'])

# Save the DataFrame to a CSV file
df.to_csv(OUTPUT_CSV_PATH, index=False)

print(f"Results have been parsed and saved to {OUTPUT_CSV_PATH}")
