# Anchor: Reducing Temporal and Spatial Output Performance Variability on Quantum Computers

This repository contains the artifacts and experimental data for the paper "Reducing Temporal and Spatial Output Performance Variability on Quantum Computers".

## Repository Structure

```
├── code/         
│   ├── 0.preprocess.py     # Pre-generate possible sub-mappings
│   ├── 1.gen_map.py        # Noisy-circuit mapping generation
│   ├── 2.tvd_learner.py    # Machine learning model training (Random Forest)
│   ├── 3.anchor.py         # Main Anchor code
│   ├── linear_prog.py      # Linear programming library
│   ├── utils.py            # Utility functions
│   └── parse_csv.py        
├── data/                   # Experimental results
│   ├── [circuit_name]/     
│   │   ├── results.txt     
│   │   ├── results_analyzed.txt 
│   │   └── results.txt_tvd.png
│   └── parsed_results.csv  # Aggregated results
├── noise_models/           # Quantum hardware noise models
```

## Version Requirements

```
qiskit = 0.43.0
qiskit-aer = 0.12.0
qiskit-ibm-provider = 0.6.0
numpy >= 1.21.0
scipy >= 1.7.0
scikit-learn >= 1.0.0
torch >= 1.10.0
matplotlib >= 3.5.0
networkx >= 2.6.0
```

## How to Use

Install dependencies: `pip install qiskit==0.43.0 qiskit-aer==0.12.0 qiskit-ibm-provider==0.6.0 numpy>=1.21.0 scipy>=1.7.0 scikit-learn>=1.0.0 torch>=1.10.0 matplotlib>=3.5.0 networkx>=2.6.0`

Run the pipeline sequentially:
1. `python code/0.preprocess.py` - Generate training data
2. `python code/1.gen_map.py` - Create circuit mappings  
3. `python code/2.tvd_learner.py` - Train ML models
4. `python code/3.anchor.py` - Execute Anchor optimization

Results are saved in `data/[circuit_name]/` with statistical analysis in `results_analyzed.txt`. Key parameters (num_mappings=12, tolerance=0.1, max_retries=100, num_runs=100) can be modified in each script.

# Code Licensing
© 2025 Rice University subject to Creative Commons Attribution 4.0 International license (Creative Commons — Attribution 4.0 International — CC BY 4.0)

Contact ptl@rice.edu for permissions.