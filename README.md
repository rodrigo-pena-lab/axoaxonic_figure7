# Figure4 Standalone Package

## Overview

This is a self-contained package for running the Figure4 simulation from the "Axo-axonic Paper". It includes all necessary code and data files to reproduce the DNP01 stimulation experiment.

## Contents

```
Figure4_standalone/
├── Figure4.py                      # Main experiment script
├── run_controlled_simulation.py    # Core simulation runner
├── neuron_models.py               # Brian2 neuron model definitions
├── fbConfig.py                    # Neuron configuration parameters
├── program_constants.py           # Global constants
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── data/
│   ├── unique_pairs_by_id_part1.csv  # Connectivity data
│   └── unique_pairs_by_id_part2.csv  # Connectivity data
└── helpers/
    ├── __init__.py
    ├── df_utils.py               # DataFrame utilities
    ├── simulation_utils/         # Simulation helpers
    │   ├── __init__.py
    │   ├── builders.py          # Network building
    │   ├── execution.py         # Simulation execution
    │   ├── helpers.py           # Utility functions
    │   └── inputs.py            # Input generation
    └── plot_utils/               # Plotting helpers
        ├── __init__.py
        ├── conductances.py
        ├── external_currents.py
        ├── helpers.py
        ├── membrane_potentials.py
        └── spike_raster.py
```

## Installation

1. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Experiment

From within the `Figure4_standalone` directory:

```bash
python Figure4.py
```

This will:
1. Load the connectivity data from the CSV files
2. Run multiple experimental conditions testing DNP01 stimulation
3. Generate voltage trace data and visualizations
4. Save results to `dnp01_figure4_results/` directory
5. Display plots of spike rasters and membrane potentials

## Experiment Description

The experiment (Murphey's protocol) tests the effects of axo-axonic neuron stimulation on DNP01 responses:

- **DNP01**: Target descending neuron (ID: 10000)
- **Axo-axonic neurons**: Excitatory neurons that form axo-axonic synapses
- **Protocol**: Compare DNP01 responses under different stimulation conditions

### Experimental Conditions

The script runs several conditions including:
1. Baseline (DNP01 stimulation only)
2. DNP01 + axo-axonic stimulation
3. DNP01 + axo-axonic (with silenced connections)
4. Various combinations of silencing axoaxonic vs non-axoaxonic inputs

## Output Files

Results are saved to `dnp01_figure4_results/`:
- `dnp01_voltage_traces.csv`: Membrane potential traces for DNP01
- `experiment_metadata.csv`: Information about each experimental condition
- PDF figures for each condition (in the working directory)

## Modifying the Experiment

### Changing Simulation Time
Edit `sim_time` in `main()`:
```python
sim_time = 500.0  # ms
```

### Adding New Neuron IDs
Edit the ID lists at the top of `Figure4.py`:
```python
EXC_AXOAXONIC_IDS = [...]  # Your neuron IDs
```

### Adjusting Stimulation Parameters
Modify the `run_controlled_simulation()` call parameters:
- `stim_rate`: Stimulation frequency (Hz)
- `stim_weight`: Stimulation weight (nS)
- `background_drive_rate`: Background activity rate

## Dependencies

- Python 3.9+
- Brian2 2.5+
- NumPy 1.21+
- Pandas 1.3+
- Matplotlib 3.4+

## Troubleshooting

### Brian2 Compilation Issues
If you encounter compilation errors, try forcing numpy backend:
```python
import brian2
brian2.prefs.codegen.target = 'numpy'
```

### Memory Issues
Reduce simulation time or the number of recorded neurons:
```python
record_fraction=0.05  # Record fewer neurons
```

## Citation

Please cite the original paper when using this code.

## Contact

For questions about this code, please contact the original authors.

