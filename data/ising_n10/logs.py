import csv
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

def parse_text_to_csv(input_txt_path, output_csv_path):
    headers = ["Experiment Number", "Expected HTVD", "Real HTVD", "Expected CTTVD", "Real CTTVD", "Expected RMTVD", "Real RMTVD", "Real EDTVD", "HTVD Time", "CT Time", "RM Time", "ED Time"]
    data = []
    current_experiment_data = []

    with open(input_txt_path, 'r') as file:
        for line in file:
            if line.startswith("Running experiment"):
                if len(current_experiment_data) == 11:
                    data.append(current_experiment_data)
                experiment_number = line.split()[2].rstrip('...')
                current_experiment_data = [experiment_number]
            elif "Expected HTVD" in line:
                value = line.split(': ')[1].strip()
                current_experiment_data.append(value)
            elif "Real   HTVD" in line:
                value = line.split(': ')[1].strip()
                current_experiment_data.append(value)
            elif "Expected CTTVD" in line:
                value = line.split(': ')[1].strip()
                current_experiment_data.append(value)
            elif "Real   CTTVD" in line:
                value = line.split(': ')[1].strip()
                current_experiment_data.append(value)
            # elif "Expected RMTVD" in line:
            #     value = line.split(': ')[1].strip()
            #     current_experiment_data.append(value)
            elif "Real   RMTVD" in line:
                value = line.split(': ')[1].strip()
                current_experiment_data.append(value)
            elif "Real   EDTVD" in line:
                value = line.split(': ')[1].strip()
                current_experiment_data.append(value)
            elif "HTVD Time" in line:
                value = line.split(': ')[1].strip()
                current_experiment_data.append(value)
            elif "CT Time" in line:
                value = line.split(': ')[1].strip()
                current_experiment_data.append(value)
            elif "RM Time" in line:
                value = line.split(': ')[1].strip()
                current_experiment_data.append(value)
            elif "ED Time" in line:
                value = line.split(': ')[1].strip()
                current_experiment_data.append(value)

    if len(current_experiment_data) == 11:
        data.append(current_experiment_data)

    experiment_numbers = [int(row[0]) for row in data]
    expected_htvd = [float(row[1]) for row in data]
    real_htvd = [float(row[2]) for row in data]
    htvd_time = [float(row[3]) for row in data]
    expected_cttvd = [float(row[4]) for row in data]
    real_cttvd = [float(row[5]) for row in data]
    ct_time = [float(row[6]) for row in data]
    # expected_rmtvd = [float(row[7]) for row in data]
    real_rmtvd = [float(row[7]) for row in data]
    rm_time = [float(row[8]) for row in data]
    real_edtvd = [float(row[9]) for row in data]
    ed_time = [float(row[10]) for row in data]

    # Calculate and print mean and standard deviation for Time
    htvd_time_mean = np.mean(htvd_time)
    ct_time_mean = np.mean(ct_time)
    rm_time_mean = np.mean(rm_time)
    ed_time_mean = np.mean(ed_time)
    htvd_time_std_dev = np.std(htvd_time)
    ct_time_std_dev = np.std(ct_time)
    rm_time_std_dev = np.std(rm_time)
    ed_time_std_dev = np.std(ed_time)

    print(f"HTVD Time: Mean={htvd_time_mean}, Std Dev={htvd_time_std_dev}")
    print(f"CT Time: Mean={ct_time_mean}, Std Dev={ct_time_std_dev}")
    print(f"RM Time: Mean={rm_time_mean}, Std Dev={rm_time_std_dev}")
    print(f"ED Time: Mean={ed_time_mean}, Std Dev={ed_time_std_dev}\n")

    # Calculate and print mean and standard deviation for Real TVD
    real_htvd_mean = np.mean(real_htvd)
    real_cttvd_mean = np.mean(real_cttvd)
    real_rmtvd_mean = np.mean(real_rmtvd)
    real_edtvd_mean = np.mean(real_edtvd)
    real_htvd_std_dev = np.std(real_htvd)
    real_cttvd_std_dev = np.std(real_cttvd)
    real_rmtvd_std_dev = np.std(real_rmtvd)
    real_edtvd_std_dev = np.std(real_edtvd)

    print(f"Real HTVD: Mean={real_htvd_mean}, Std Dev={real_htvd_std_dev}")
    print(f"Real CTTVD: Mean={real_cttvd_mean}, Std Dev={real_cttvd_std_dev}")
    print(f"Real RMTVD: Mean={real_rmtvd_mean}, Std Dev={real_rmtvd_std_dev}")
    print(f"Real EDTVD: Mean={real_edtvd_mean}, Std Dev={real_edtvd_std_dev}\n")

    # Calculate and print mean and standard deviation for Expected TVD
    # expected_htvd_mean = np.mean(expected_htvd)
    # expected_cttvd_mean = np.mean(expected_cttvd)
    # expected_rmtvd_mean = np.mean(expected_rmtvd)
    # expected_htvd_std_dev = np.std(expected_htvd)
    # expected_cttvd_std_dev = np.std(expected_cttvd)
    # expected_rmtvd_std_dev = np.std(expected_rmtvd)

    # print(f"Expected HTVD: Mean={expected_htvd_mean}, Std Dev={expected_htvd_std_dev}")
    # print(f"Expected CTTVD: Mean={expected_cttvd_mean}, Std Dev={expected_cttvd_std_dev}")
    # print(f"Expected RMTVD: Mean={expected_rmtvd_mean}, Std Dev={expected_rmtvd_std_dev}\n")

    # Plot 3: Mean Real TVD with Std Dev
    real_tvd_means = [real_htvd_mean, real_cttvd_mean, real_rmtvd_mean, real_edtvd_mean]
    real_tvd_std_devs = [real_htvd_std_dev, real_cttvd_std_dev, real_rmtvd_std_dev, real_edtvd_std_dev]
    x_pos = np.arange(len(real_tvd_means))
    plt.bar(x_pos, real_tvd_means, yerr=real_tvd_std_devs, align='center', alpha=0.7, capsize=10, color=['blue', 'green', 'red', 'purple'])
    plt.xticks(x_pos, ['Real HTVD', 'Real CTTVD', 'Real RMTVD', 'Real EDTVD'])
    plt.ylabel('Mean TVD')
    plt.title(f'Mean Real TVD with Std Dev for ising_n10')
    for i in range(len(real_tvd_means)):
        plt.text(i, real_tvd_means[i] + real_tvd_std_devs[i], f'{real_tvd_std_devs[i]:.4f}', ha='center', va='bottom')
    plt.savefig(f"{input_txt_path}_tvd.png")
    plt.close()

    with open(output_csv_path, mode='w', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(headers)
        writer.writerows(data)

# For running without argparse
filename = "results.txt"
output_csv_path = f"{filename}.csv"
sys.stdout = open("results_analyzed.txt", "w")

parse_text_to_csv(filename, output_csv_path)
sys.stdout.close()
sys.stdout = sys.__stdout__
