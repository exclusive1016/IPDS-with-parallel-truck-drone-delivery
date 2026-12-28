# IPDS-with-parallel-truck-drone-delivery

Code, test instances, and computational results for the paper 
"Integrated Production and Parallel Truck-Drone Delivery Scheduling 
to Minimize the Makespan: Complexity and Algorithms".

## 1. Repository Structure

- `data/`: Test instances and the instance generation script 
  (`data_generation.py`).
- `MIP/`: Implementations of the MIP model, the proposed approximation 
  algorithms, and the baseline heuristics 
  (`demo_problem_MIP_multi_processing_replicate.py`).
- `Results/`: Instance-level computational results, the summary of 
  experimental results (`experiment_summary.xlsx`), and the result 
  summarization script (`summarize_results.py`).

## 2. Dependencies

- Python 3.11
- Gurobi Optimizer (with a valid license)
- Required Python packages:

```bash
pip install numpy pandas scipy openpyxl gurobipy
```

## 3. How to Run

Run the following commands from the root directory of the repository.

### Generate test instances (optional)

The test instances used in the paper are already provided in `data/`.

```bash
python data/data_generation.py
```

### Run computational experiments

For example, to evaluate the P3 instances with 20 jobs:

```bash
python MIP/demo_problem_MIP_multi_processing_replicate.py --file base_instances_P3.json --n 20 --instances-dir data --output-dir New_results
```

To reproduce all computational experiments:

```bash
python MIP/demo_problem_MIP_multi_processing_replicate.py --all --instances-dir data --output-dir New_results
```

To evaluate only the approximation algorithms and baseline heuristics, 
add `--heuristic-only` to the command. This option does not require 
a Gurobi license.

The default Gurobi time limits are 3600 seconds for instances with 
$n\leq20$ and 600 seconds for larger instances, with `MIPGap = 0.005`.

### Summarize computational results

```bash
python Results/summarize_results.py --input Results/Instance_level_results --output Results/experiment_summary_reproduced.xlsx
```
