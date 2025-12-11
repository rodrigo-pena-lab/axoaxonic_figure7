"""
Murphey's experiment: Testing DNP01 electrode stimulation effects on axo-axonic network response.

Protocol:
1. Background drive to all neurons EXCEPT DNP01 and axo-axonic neurons
2. External electrode stimulation of DNP01 at 100Hz, 1ms pulses
3. After 4 DNP01 stimulations (40ms), trigger axo-axonic current injection for 55ms
4. Compare spiking (51 pA) vs subthreshold (50 pA) regimes
"""

import matplotlib.pyplot as plt
import brian2 as b2
import pandas as pd
import numpy as np

# Standalone imports - no sys.path manipulation needed
from helpers.df_utils import (
    load_connectivity,
    clean_connectivity_data,
    create_neuron_names_from_instances,
    get_excitatory_presynaptic_neurons,
    silence_specific_connections,
)
from helpers.simulation_utils import (
    build_network,
    map_synapses_to_exc_inh,
    collect_ensure_ids,
    create_external_current_controller,
)
from helpers.plot_utils import (
    combine_plots,
    plot_spike_raster_indep_v2,
    plot_membrane_potentials_indep,
    plot_conductances_indep,
    plot_external_currents_indep,
)

from run_controlled_simulation import run_controlled_simulation
from fbConfig import flybrian_neuron_profiles

# Experiment constants
DNP01_ID = 10000
INH_AXOAXONIC_IDS = [16186, 18306, 17558]
EXC_AXOAXONIC_IDS = [152261, 16900, 20444, 21041, 21589, 22275, 23949, 24038]

AXOAXONIC_IDS = EXC_AXOAXONIC_IDS

DNP01_STIM_FREQ = 0  # Hz
DNP01_STIM_DURATION = 0  # ms
SPIKING_AMPLITUDE = 0  # pA

SUBTHRESHOLD_AMPLITUDE = 0  # pA

# Protocol timing
AXOAXONIC_START_TIME = 0  # ms (after 4 stimulations at 100Hz)
AXOAXONIC_DURATION = 0  # ms
AXOAXONIC_AMPLITUDE = 2250  # pA (adjust as needed)


def create_dnp01_schedule(sim_time_ms: float) -> list[tuple[float, float]]:
    """Create DNP01 stimulation schedule: 100Hz, 1ms pulses."""
    schedule = []
    current_time = 0
    while current_time < sim_time_ms:
        start_time = current_time
        stop_time = current_time + DNP01_STIM_DURATION
        schedule.append((start_time, stop_time))
        current_time += 1000 / DNP01_STIM_FREQ  # 10ms intervals for 100Hz
    return schedule


def create_axoaxonic_schedule(sim_time_ms: float) -> list[tuple[float, float]]:
    """Create axo-axonic stimulation schedule: ONE 55ms burst starting at 40ms."""
    if sim_time_ms > AXOAXONIC_START_TIME:
        return [(AXOAXONIC_START_TIME, AXOAXONIC_START_TIME + AXOAXONIC_DURATION)]
    else:
        return []


def create_external_axoaxonic_controller(
    neurons: b2.NeuronGroup,
    axoaxonic_indices: list[int],
    amplitude: b2.Quantity,
    schedule: list[tuple[float, float]]
) -> b2.NetworkOperation | None:
    """
    Create external current controller for axo-axonic neurons.
    Similar to create_external_current_controller but for multiple neurons.
    """
    if not axoaxonic_indices or not schedule:
        return None
    
    print(f"Setting up axo-axonic external current controller for {len(axoaxonic_indices)} neurons")
    print(f"Amplitude: {amplitude/b2.pA:.1f} pA")
    print(f"Schedule: {schedule}")
    
    @b2.network_operation(dt=0.1*b2.ms)
    def update_axoaxonic_current(t):
        t_ms = t / b2.ms
        
        # Check if we're in any active time window
        is_active = any(start <= t_ms <= stop for start, stop in schedule)
        
        # Set current for all axo-axonic neurons
        for idx in axoaxonic_indices:
            if is_active:
                neurons.I_ext[idx] = amplitude
            else:
                neurons.I_ext[idx] = 0 * b2.pA
    
    return update_axoaxonic_current


def setup_network(modified_df=None, additional_ensure_ids=None):
    """Set up a fresh network for each simulation.
    
    Parameters:
    -----------
    modified_df : pd.DataFrame, optional
        Pre-modified connectivity dataframe. If None, loads default connectivity.
    additional_ensure_ids : list[int], optional
        Additional neuron IDs to ensure are in the network
    """
    print("Setting up network...")
    
    # Load and build network
    if modified_df is None:
        df = load_connectivity(None)  # Use default
        df = clean_connectivity_data(df)
    else:
        df = modified_df
        print("Using pre-modified connectivity dataframe")
    
    params = dict(
        model_type="vnc_ace_gab_glu",
        **flybrian_neuron_profiles["new_churgin_projection_neuron"],
        initial_voltage="V_reset"
    )
    
    # Ensure all important neurons are included
    priority_ids = [DNP01_ID] + AXOAXONIC_IDS
    if additional_ensure_ids:
        priority_ids.extend(additional_ensure_ids)
    
    ensure_ids = collect_ensure_ids(
        df,
        priority_ids=priority_ids,
        stimulate_ids=AXOAXONIC_IDS,  
    )
    print("Length of ensure ids in Murphey Experiment: ", len(ensure_ids))
    neurons, synapses, id2idx, idx2id = build_network(
        df, params,
        sample=None,
        ensure_ids=ensure_ids,
        nt_filter=None
    )
    
    # Split into excitatory/inhibitory
    grouping = map_synapses_to_exc_inh(
        synapses,
        nt_role_map={
            "acetylcholine": "exc",
            "gaba": "inh", 
            "glutamate": "inh",
            "unknown": "unknown"
        }
    )
    exc_syn = grouping["exc"]
    inh_syn = grouping["inh"]
    
    N = len(neurons)
    print(f"Network: {N} neurons, {sum(syn.N for syn in exc_syn)} exc synapses, "
          f"{sum(syn.N for syn in inh_syn)} inh synapses")
    
    # Verify all important neurons are present
    missing_ids = [nid for nid in [DNP01_ID] + AXOAXONIC_IDS if nid not in id2idx]
    if missing_ids:
        print(f"WARNING: Missing important neuron IDs: {missing_ids}")
    else:
        print(f"✓ All important neurons present: DNP01 + {len(AXOAXONIC_IDS)} axo-axonic")
    
    # DEBUG: Verify actual synaptic weights in built network
    if DNP01_ID in id2idx:
        dnp01_idx = id2idx[DNP01_ID]
        axoaxonic_indices = [id2idx[nid] for nid in EXC_AXOAXONIC_IDS if nid in id2idx]
        
        # Check excitatory synapses from axoaxonic to DNP01
        total_axo_syn_weight = 0
        axo_syn_count = 0
        for syn in exc_syn:
            # Check connections where pre is axoaxonic and post is DNP01
            for i in range(len(syn.i)):
                if syn.i[i] in axoaxonic_indices and syn.j[i] == dnp01_idx:
                    total_axo_syn_weight += syn.w[i] / b2.nS
                    axo_syn_count += 1
        
        print(f"DEBUG NETWORK: Axoaxonic->DNP01 synapses in built network: {axo_syn_count}")
        print(f"DEBUG NETWORK: Total synaptic weight: {total_axo_syn_weight:.2f} nS")
    
    return neurons, exc_syn, inh_syn, id2idx, idx2id, df


def run_murphey_condition_with_particular_ids_to_simulate(
    ids_to_stimulate: list[int] = AXOAXONIC_IDS,
    ids_to_record: list[int] = AXOAXONIC_IDS,
    sim_time: float = 500.0,
    condition_name: str = "Unknown",
    modified_df=None,
    additional_ensure_ids: list[int] = None
) -> tuple[b2.SpikeMonitor, b2.StateMonitor, dict]:
    """
    Run a single Murphey experiment condition.
    
    This function creates a fresh network, sets up external current controllers,
    and uses run_controlled_simulation with additional_objects.
    
    Parameters:
    -----------
    ids_to_stimulate : list[int]
        Neuron IDs to stimulate
    ids_to_record : list[int]
        Neuron IDs to record
    sim_time : float
        Simulation time in ms
    condition_name : str
        Name for this condition
    modified_df : pd.DataFrame, optional
        Pre-modified connectivity dataframe
    additional_ensure_ids : list[int], optional
        Additional neuron IDs to ensure are in the network
    """
    print(f"\n{'='*60}")
    print(f"RUNNING: {condition_name}")
    print("="*60)
    
    # Set up fresh network for this simulation
    neurons, exc_syn, inh_syn, id2idx, idx2id, df = setup_network(modified_df, additional_ensure_ids)

    # Convert IDs to indices
    dnp01_idx = id2idx[DNP01_ID]
    axoaxonic_indices = [id2idx[nid] for nid in AXOAXONIC_IDS if nid in id2idx]
    
    
    
    spike_mon, state_mon = run_controlled_simulation(
        neurons=neurons,
        exc_synapses=exc_syn,
        inh_synapses=inh_syn,
        runtime=sim_time * b2.ms,
        id2idx=id2idx,
        idx2id=idx2id,
        
        # NO synaptic stimulation - we're using external current only
        stimulate_ids=ids_to_stimulate,
        stim_rate=10 * b2.Hz,
        stim_weight=40 * b2.nS,
        
        background_drive_rate=30.0 * b2.Hz,
        background_drive_weight=5.0 * b2.nS,
        
        # Recording setup - prioritize important neurons
        priority_record_ids=ids_to_record,
        record_fraction=0.09,
        
        # No silencing
        silence_ids=None,
        silence_rate=0 * b2.Hz,
        silence_weight=0 * b2.nS,

    )
    
    # Return results including network info for plotting
    network_info = {
        'id2idx': id2idx,
        'idx2id': idx2id,
        'dnp01_idx': dnp01_idx,
        'axoaxonic_indices': axoaxonic_indices,
    }
    
    return spike_mon, state_mon, network_info, df



def extract_voltage_traces(
    simulation_results: list[tuple],
    network_data: dict,
    experiment_configs: list[dict],
    target_id: int = 10000
) -> pd.DataFrame:
    """
    Extract DNP01 voltage traces from all simulation results.
    
    Parameters:
    -----------
    simulation_results : list[tuple]
        List of (spike_mon, state_mon) tuples from experiments
    network_data : dict
        Network data including id2idx mapping
    experiment_configs : list[dict]
        Experiment configurations used
    target_id : int
        ID of target neuron (DNP01)
        
    Returns:
    --------
    pd.DataFrame: DataFrame with time and voltage traces for each experiment
    """
    traces_data = {'time_ms': None}
    
    for i, ((spike_mon, state_mon), config) in enumerate(zip(simulation_results, experiment_configs)):
        experiment_name = config['name']
        
        # Find DNP01's index in this network
        id2idx = network_data['id2idx']
        if target_id not in id2idx:
            print(f"Warning: Target neuron {target_id} not found in {experiment_name}")
            continue
            
        target_idx = id2idx[target_id]
        
        # Extract voltage trace for DNP01
        if target_idx in state_mon.record:
            target_record_idx = list(state_mon.record).index(target_idx)
            voltage_trace = state_mon.v[target_record_idx] / b2.mV  # Convert to mV
            time_trace = state_mon.t / b2.ms  # Convert to ms
            
            # Store time array (should be same for all experiments)
            if traces_data['time_ms'] is None:
                traces_data['time_ms'] = time_trace
            
            # Store voltage trace
            traces_data[experiment_name] = voltage_trace
            
            print(f"Extracted voltage trace for {experiment_name}: "
                  f"{len(voltage_trace)} points, "
                  f"range: {np.min(voltage_trace):.2f} to {np.max(voltage_trace):.2f} mV")
        else:
            print(f"Warning: Target neuron not recorded in {experiment_name}")
            traces_data[experiment_name] = np.full_like(traces_data['time_ms'], np.nan)
    
    return pd.DataFrame(traces_data)


def save_results(
    voltage_df: pd.DataFrame,
    experiment_configs: list[dict],
    output_dir: str = "dnp01_figure4_results"
) -> None:
    """
    Save voltage traces and experiment metadata to files.
    
    Parameters:
    -----------
    voltage_df : pd.DataFrame
        DataFrame containing voltage traces
    experiment_configs : list[dict]
        Experiment configurations used
    output_dir : str
        Directory to save results
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Save voltage traces
    voltage_file = os.path.join(output_dir, "dnp01_voltage_traces.csv")
    voltage_df.to_csv(voltage_file, index=False)
    print(f"Saved voltage traces to: {voltage_file}")
    
    # Save experiment metadata
    metadata = []
    for i, config in enumerate(experiment_configs):
        metadata.append({
            'experiment_index': i,
            'experiment_name': config['name'],
            'file_name': config.get('file_name', 'unknown'),
            'stimulated_neuron_ids': str(config['ids_to_stimulate']),
            'recorded_neuron_ids': str(config['ids_to_record'])
        })
    
    metadata_df = pd.DataFrame(metadata)
    metadata_file = os.path.join(output_dir, "experiment_metadata.csv")
    metadata_df.to_csv(metadata_file, index=False)
    print(f"Saved experiment metadata to: {metadata_file}")


def main():
    """Run Murphey's experiment comparing spiking vs subthreshold DNP01 stimulation."""
    
    sim_time = 500.0  # ms

    DNP01_COLORS = {DNP01_ID: 'black'}

    INH_AXOAXONIC_COLOR = '#6A78B8'
    INH_AXOAXONIC_COLORS = {
        INH_AXOAXONIC_IDS[0]: INH_AXOAXONIC_COLOR,
        INH_AXOAXONIC_IDS[1]: INH_AXOAXONIC_COLOR,
        INH_AXOAXONIC_IDS[2]: INH_AXOAXONIC_COLOR
    }

    EXC_AXOAXONIC_COLOR = '#E2575B'
    EXC_AXOAXONIC_COLORS = {
        EXC_AXOAXONIC_IDS[0]: EXC_AXOAXONIC_COLOR,
        EXC_AXOAXONIC_IDS[1]: EXC_AXOAXONIC_COLOR,
        EXC_AXOAXONIC_IDS[2]: EXC_AXOAXONIC_COLOR,
        EXC_AXOAXONIC_IDS[3]: EXC_AXOAXONIC_COLOR,
        EXC_AXOAXONIC_IDS[4]: EXC_AXOAXONIC_COLOR,
        EXC_AXOAXONIC_IDS[5]: EXC_AXOAXONIC_COLOR,
        EXC_AXOAXONIC_IDS[6]: EXC_AXOAXONIC_COLOR,
        EXC_AXOAXONIC_IDS[7]: EXC_AXOAXONIC_COLOR,
    }

    # Load connectivity data once to create modified versions
    print("\n" + "="*60)
    print("PREPARING CONNECTIVITY DATA")
    print("="*60)
    
    base_df = load_connectivity(None)
    base_df = clean_connectivity_data(base_df)
    
    # Get excitatory presynaptic neurons connected to DNP01
    exc_presynaptic_to_dnp01 = get_excitatory_presynaptic_neurons(base_df, DNP01_ID)
    
    # Identify non-axoaxonic excitatory neurons (the ones we'll silence in one condition, stimulate in another)
    non_axoaxonic_exc = [nid for nid in exc_presynaptic_to_dnp01 if nid not in EXC_AXOAXONIC_IDS]
    
    print(f"\nTotal excitatory presynaptic neurons to DNP01: {len(exc_presynaptic_to_dnp01)}")
    print(f"Axoaxonic neurons: {len(EXC_AXOAXONIC_IDS)}")
    print(f"Non-axoaxonic excitatory neurons: {len(non_axoaxonic_exc)}")
    
    # Create modified dataframe 1: silence non-axoaxonic, preserve axoaxonic
    print(f"\n{'='*60}")
    print("CONDITION 1: Silencing non-axoaxonic excitatory inputs...")
    print(f"{'='*60}")
    silenced_non_axo_df = silence_specific_connections(
        base_df,
        source_ids=exc_presynaptic_to_dnp01,
        target_id=DNP01_ID,
        exclude_source_ids=EXC_AXOAXONIC_IDS,
        verbose=True
    )
    
    # Create modified dataframe 2: silence axoaxonic, preserve non-axoaxonic
    print(f"\n{'='*60}")
    print("CONDITION 2: Silencing axoaxonic excitatory inputs...")
    print(f"{'='*60}")
    silenced_axo_df = silence_specific_connections(
        base_df,
        source_ids=EXC_AXOAXONIC_IDS,
        target_id=DNP01_ID,
        exclude_source_ids=None,
        verbose=True
    )
    silenced_axo_non_axo_df = silence_specific_connections(
        base_df,
        source_ids=EXC_AXOAXONIC_IDS+non_axoaxonic_exc,
        target_id=DNP01_ID,
        exclude_source_ids=None,
        verbose=True
    )
    
    # Create color scheme for non-axoaxonic neurons
    NON_AXOAXONIC_COLOR = '#4CAF50'  # Green color for non-axoaxonic excitatory
    NON_AXOAXONIC_COLORS = {nid: NON_AXOAXONIC_COLOR for nid in non_axoaxonic_exc}
    
    print(f"\nDEBUG: Color groups:")
    print(f"  DNP01: 1 neuron (black)")
    print(f"  EXC_AXOAXONIC: {len(EXC_AXOAXONIC_IDS)} neurons (red)")
    print(f"  NON_AXOAXONIC_EXC: {len(non_axoaxonic_exc)} neurons (green)")
    print(f"  Total neurons with colors: {1 + len(EXC_AXOAXONIC_IDS) + len(non_axoaxonic_exc)}")
    
    # Define conditions - original and modified versions
    conditions = [
        # Original conditions
        {
            'name': 'Stimulating DNp01 - Baseline (No axo-axonic stimulation)', 
            'ids_to_stimulate': [DNP01_ID],
            'ids_to_record': [DNP01_ID] + non_axoaxonic_exc + EXC_AXOAXONIC_IDS,
            'file_name': 'dnp01[O]_baseline',
            'colors': {
                **DNP01_COLORS,
                **NON_AXOAXONIC_COLORS,
                **EXC_AXOAXONIC_COLORS
            },
            'modified_df': None,
        },
        {
            'name': 'Stimulating DNp01 with EXC axo-axonic neurons',
            'ids_to_stimulate': [DNP01_ID]+EXC_AXOAXONIC_IDS,
            'ids_to_record': [DNP01_ID]+non_axoaxonic_exc + EXC_AXOAXONIC_IDS,
            'file_name': 'dnp01[O]_exc_axoaxonic[O]',
            'colors': {
                **DNP01_COLORS,
                **EXC_AXOAXONIC_COLORS,
                **NON_AXOAXONIC_COLORS
            },
            'modified_df': None,
        },
        # KEY COMPARISON: Same stimulation as above, but axoaxonic connections SILENCED
        {
            'name': 'Stimulating DNp01 with EXC axo-axonic neurons (SILENCED connections)',
            'ids_to_stimulate': [DNP01_ID]+EXC_AXOAXONIC_IDS,
            'ids_to_record': [DNP01_ID]+non_axoaxonic_exc + EXC_AXOAXONIC_IDS,
            'file_name': 'dnp01[O]_exc_axoaxonic[OX]',
            'colors': {
                **DNP01_COLORS,
                **EXC_AXOAXONIC_COLORS,
                **NON_AXOAXONIC_COLORS
            },
            'modified_df': silenced_axo_df,
        },
        # Modified conditions with silenced non-axoaxonic excitatory inputs
        {
            'name': 'Stimulating DNp01 with EXC axo-axonic neurons (Silenced non-axoaxonic exc inputs)',
            'ids_to_stimulate': [DNP01_ID]+EXC_AXOAXONIC_IDS,
            'ids_to_record': [DNP01_ID]+non_axoaxonic_exc + EXC_AXOAXONIC_IDS,
            'file_name': 'dnp01[O]_exc_axoaxonic[O]_exc_non_axoaxonic[X]',
            'colors': {
                **DNP01_COLORS,
                **EXC_AXOAXONIC_COLORS,
                **NON_AXOAXONIC_COLORS
            },
            'modified_df': silenced_non_axo_df,
        },
        # New condition: stimulate non-axoaxonic, silence axoaxonic
        {
            'name': 'Stimulating DNp01 with non-axoaxonic EXC neurons (Silenced axoaxonic)',
            'ids_to_stimulate': [DNP01_ID] + non_axoaxonic_exc,
            'ids_to_record': [DNP01_ID] + non_axoaxonic_exc + EXC_AXOAXONIC_IDS,
            'file_name': 'dnp01[O]_exc_non_axoaxonic[O]_exc_axoaxonic[X]',
            'colors': {
                **DNP01_COLORS,
                **NON_AXOAXONIC_COLORS,
                **EXC_AXOAXONIC_COLORS
            },
            'modified_df': silenced_axo_df,
        },
    ]
    
    # Storage for results
    all_results = []
    latency_results = []
    # Run each condition (rebuild network each time to avoid Brian2 conflicts)
    for i, condition in enumerate(conditions):
        print(f"\n{'='*80}")
        print(f"STARTING CONDITION {i+1}/{len(conditions)}")
        print(f"{'='*80}")
        
        # CRITICAL: Clear Brian2 state before each simulation
        b2.start_scope()
        b2.seed(1000)  # Ensure reproducibility
        
        # DEBUG: Verify dataframe connectivity differences
        if condition['modified_df'] is not None:
            df_to_use = condition['modified_df']
            # Check axoaxonic connections to DNP01
            axo_to_dnp01 = df_to_use[
                (df_to_use['preId'].isin(EXC_AXOAXONIC_IDS)) & 
                (df_to_use['postId'] == DNP01_ID)
            ]
            total_axo_weight = axo_to_dnp01['total_weight'].sum()
            print(f"DEBUG: Using MODIFIED dataframe")
            print(f"DEBUG: Total synaptic weight from axoaxonic to DNP01: {total_axo_weight:.2f}")
            print(f"DEBUG: Number of axoaxonic->DNP01 connections: {len(axo_to_dnp01)}")
        else:
            print(f"DEBUG: Using BASE dataframe (no modifications)")
            axo_to_dnp01 = base_df[
                (base_df['preId'].isin(EXC_AXOAXONIC_IDS)) & 
                (base_df['postId'] == DNP01_ID)
            ]
            total_axo_weight = axo_to_dnp01['total_weight'].sum()
            print(f"DEBUG: Total synaptic weight from axoaxonic to DNP01: {total_axo_weight:.2f}")
            print(f"DEBUG: Number of axoaxonic->DNP01 connections: {len(axo_to_dnp01)}")
        
        spike_mon, state_mon, network_info, df = run_murphey_condition_with_particular_ids_to_simulate(
            ids_to_stimulate=condition['ids_to_stimulate'],
            ids_to_record=condition['ids_to_record'],
            sim_time=sim_time,
            condition_name=condition['name'],
            modified_df=condition['modified_df'],
            additional_ensure_ids=non_axoaxonic_exc
        )

        
        all_results.append({
            'condition': condition,
            'spike_mon': spike_mon,
            'state_mon': state_mon,
            'network_info': network_info,
            'df': df,
        })
    
    # Extract and save voltage traces
    print(f"\n{'='*60}")
    print("EXTRACTING AND SAVING VOLTAGE TRACES")
    print("="*60)
    
    # Prepare data for extraction
    simulation_results = [(r['spike_mon'], r['state_mon']) for r in all_results]
    network_data = all_results[0]['network_info']
    
    # Extract voltage traces
    voltage_df = extract_voltage_traces(
        simulation_results,
        network_data,
        conditions,
        target_id=DNP01_ID
    )
    
    # Save results
    save_results(voltage_df, conditions)
    
    # Visualize results
    print(f"\n{'='*60}")
    print("VISUALIZING RESULTS")
    print("="*60)
    
    runtime = sim_time * b2.ms


    for result in latency_results:
        if result and result['mean_latency'] is not None:
            print(f"{result['condition']}: {result['mean_latency']:.2f}ms (n={result['n_latencies']})")
        else:
            print(f"{result['condition'] if result else 'Unknown'}: No valid latencies")

    for result in all_results:
        condition = result['condition']
        spike_mon = result['spike_mon']
        state_mon = result['state_mon']
        network_info = result['network_info']
        idx2id = network_info['idx2id']
        id2idx = network_info['id2idx']
        df = result['df']
        
        print(f"\nPlotting: {condition['name']}")
        
        # DEBUG: Check which neurons are in the network vs highlight list
        print(f"DEBUG: Total neurons in network: {len(idx2id)}")
        print(f"DEBUG: Neurons to highlight: {len(condition['ids_to_record'])}")
        missing_from_network = [nid for nid in condition['ids_to_record'] if nid not in id2idx]
        if missing_from_network:
            print(f"DEBUG WARNING: {len(missing_from_network)} neurons in highlight list not found in network!")
            print(f"DEBUG: Missing IDs (first 10): {missing_from_network[:10]}")
        
        missing_colors = [nid for nid in condition['ids_to_record'] if nid in id2idx and nid not in condition['colors']]
        if missing_colors:
            print(f"DEBUG WARNING: {len(missing_colors)} neurons in highlight list have no color assigned!")
            print(f"DEBUG: Missing color IDs (first 10): {missing_colors[:10]}")
        
        # CREATE NEURON NAMES MAPPING
        neuron_names = create_neuron_names_from_instances(df)
    
        # Spike raster - show all important neurons
        raster_fig = plot_spike_raster_indep_v2(
            spike_mon,
            state_mon, 
            runtime,
            idx2id=idx2id,
            neuron_names=neuron_names,
            highlight_neuron_ids=condition['ids_to_record'],
            show_neuron_ids=condition['ids_to_record'],
            y_axis_mode="full",
            manual_colors=condition['colors'],
            show_legend=False,
        )
        raster_fig.suptitle(f"Murphey Experiment - {condition['name']}")
        
        # Membrane potential - focus on DNP01
        membrane_fig = plot_membrane_potentials_indep(
            state_mon,
            runtime,
            idx2id=idx2id,
            ensure_ids=[DNP01_ID],
            max_neurons=1,
            manual_colors=condition['colors'],
            show_legend=False,
        )
        membrane_fig.suptitle(f"DNP01 Membrane Potential - {condition['name']}")

        # Combine plots
        combined_fig = combine_plots(raster_fig, membrane_fig, figsize=(8, 8))
        combined_fig.set_size_inches(8, 8)
        combined_fig.suptitle(condition["file_name"].replace("_", " "))
        combined_fig.savefig(
            f'{condition["file_name"]}.pdf',
            bbox_inches='tight',
            pad_inches=0.1
        )
    
    plt.show()
    
    print("\n" + "="*60)
    print("MURPHEY'S EXPERIMENT COMPLETED!")
    print("="*60)
    print(f"Protocol summary:")
    print(f"- DNP01 stimulation: {DNP01_STIM_FREQ}Hz, {DNP01_STIM_DURATION}ms pulses")
    print(f"- Axo-axonic stimulation: {AXOAXONIC_DURATION}ms burst starting at {AXOAXONIC_START_TIME}ms")
    print(f"- All stimulation via EXTERNAL CURRENT using additional_objects")
    print(f"- Conditions: {[c['name'] for c in conditions]}")
    
    
    return all_results


if __name__ == "__main__":
    main()

