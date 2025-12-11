# run_controlled_simulation.py
"""
Generic Brian-2 simulation script for controlled simulations.
"""
from typing import Dict, List, Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import brian2 as b2
from fbConfig import flybrian_neuron_profiles
from helpers.df_utils import (
    load_connectivity,
    clean_connectivity_data,
)
from helpers.simulation_utils import (
    build_network,
    map_synapses_to_exc_inh,
    _g_var_from_syn,
    create_controlled_input_indices,
    create_controlled_inputs,
    execute_simulation,
    collect_ensure_ids,
)
from helpers.plot_utils.helpers import combine_plots
from helpers.plot_utils.spike_raster import plot_spike_raster_indep_v2
from helpers.plot_utils.membrane_potentials import plot_membrane_potentials_indep
from helpers.plot_utils.conductances import plot_conductances_indep

from program_constants import RECORD_FRACTION

PRIORITY_IDS = [10000, 19120, 10410]

def run_controlled_simulation(
    neurons: b2.NeuronGroup,
    exc_synapses: List[b2.Synapses],
    inh_synapses: List[b2.Synapses],
    runtime: b2.Quantity,
    *,
    id2idx: Dict[int, int],
    idx2id: Dict[int, int],
    silence_ids: List[int] = None,
    stimulate_ids: List[int] = None,
    priority_record_ids: List[int] = None,
    record_fraction: float = RECORD_FRACTION,
    visualize: bool = True,
    stim_rate: b2.Quantity = 10*b2.Hz,
    stim_weight: b2.Quantity = 10*b2.nS,
    silence_rate: b2.Quantity = 0*b2.Hz,
    silence_weight: b2.Quantity = 0*b2.nS,
    background_drive_rate: b2.Quantity = 30 * b2.Hz,
    background_drive_weight: b2.Quantity = 5 * b2.nS,
    background_exclude_ids: List[int] = None,
    additional_objects: List[Any] = None,
):
    """
    Modular version of run_controlled_simulation using the refactored helpers.
    """
    N = len(neurons)
    print("Total number of neurons to simulate: ", N)

    silence_indices, stimulate_indices = create_controlled_input_indices(
        id2idx=id2idx,
        silence_ids=silence_ids,
        stimulate_ids=stimulate_ids,
    )

    background_exclude_indices = []
    if background_exclude_ids:
        missing = [nid for nid in background_exclude_ids if nid not in id2idx]
        if missing:
            print(f"WARNING: Background exclude IDs not found in id2idx: {missing}")
        background_exclude_indices = [id2idx[nid] for nid in background_exclude_ids if nid in id2idx]
        print(f"Excluding {len(background_exclude_indices)} neurons from background drive")
    
    spike_mon, state_mon, record_indices = prepare_simulation_recording(
        neurons=neurons,
        exc_synapses=exc_synapses,
        inh_synapses=inh_synapses,
        priority_record_ids=priority_record_ids,
        silence_indices=silence_indices,
        stimulate_indices=stimulate_indices,
        record_fraction=record_fraction,
        id2idx=id2idx,
    )
    
    (stim_pg, stim_syn), (sil_pg, sil_syn) = create_controlled_inputs(
        neurons=neurons,
        exc_synapses=exc_synapses,
        inh_synapses=inh_synapses,
        stimulate_indices=stimulate_indices,
        silence_indices=silence_indices,
        stim_rate=stim_rate,
        stim_weight=stim_weight,
        silence_rate=silence_rate,
        silence_weight=silence_weight,
    )

    net = execute_simulation(
        neurons=neurons,
        exc_synapses=exc_synapses,
        inh_synapses=inh_synapses,
        spike_mon=spike_mon,
        state_mon=state_mon,
        runtime=runtime,
        stim_pair=(stim_pg, stim_syn),
        silence_pair=(sil_pg, sil_syn),
        background_drive_rate=background_drive_rate,
        background_drive_weight=background_drive_weight,
        background_exclude_indices=background_exclude_indices,
        record_indices=record_indices,
        silence_indices=silence_indices,
        stimulate_indices=stimulate_indices,
        additional_objects=additional_objects,
    )
        
    return spike_mon, state_mon

def prepare_simulation_recording(
    neurons: b2.NeuronGroup,
    exc_synapses: List[b2.Synapses],
    inh_synapses: List[b2.Synapses],
    priority_record_ids: List[int] = None,
    silence_indices: List[int] = None,
    stimulate_indices: List[int] = None,
    record_fraction: float = RECORD_FRACTION,
    id2idx: Dict[int, int] = None,
):
    N = len(neurons)
    record_n = max(1, int(N * record_fraction))
    
    priority_indices = []
    if priority_record_ids:
        not_found = [nid for nid in priority_record_ids if nid not in id2idx]
        if not_found:
            print(f"\033[91mPriority neurons not found in id2idx: {not_found}\033[0m")
        priority_indices = [id2idx[nid] for nid in priority_record_ids if nid in id2idx]
        print(f"Prioritizing {len(priority_indices)} neurons for recording")

    neurons_of_interest = list(set(priority_indices))
    print("Neurons of interest length: ", len(neurons_of_interest))
    remaining_slots = record_n - len(neurons_of_interest)
    
    if remaining_slots > 0:
        additional_neurons = [idx for idx in set(silence_indices + stimulate_indices) 
                            if idx not in neurons_of_interest]
        n_to_add = min(remaining_slots, len(additional_neurons))
        neurons_of_interest.extend(additional_neurons[:n_to_add])
        remaining_slots = record_n - len(neurons_of_interest)
        
    inh_receivers = set()
    for syn in inh_synapses:
        inh_receivers.update(syn.j)
    inh_receivers = list(inh_receivers)
    print("Neurons that receive inhibitory inputs: ", len(inh_receivers))
    
    if remaining_slots > 0 and inh_receivers:
        n_inh_rec = min(remaining_slots // 2, len(inh_receivers))
        inh_sample = [idx for idx in inh_receivers[:n_inh_rec] if idx not in neurons_of_interest]
        neurons_of_interest.extend(inh_sample)
        remaining_slots = record_n - len(neurons_of_interest)
    
    if remaining_slots > 0:
        other_neurons = list(set(range(N)) - set(neurons_of_interest))
        if len(other_neurons) > 0:
            random_sample = np.random.choice(
                other_neurons, 
                min(remaining_slots, len(other_neurons)), 
                replace=False
            ).tolist()
            neurons_of_interest.extend(random_sample)
    
    record_indices = neurons_of_interest[:record_n]
    
    vars_to_record = ['v']
    try:
        _ = neurons.I_ext
        vars_to_record.append('I_ext')
        print("I_ext variable found, will record it")
    except AttributeError:
        print("I_ext variable not found in this model, skipping")
    conductance_vars = set()
    
    for syn in exc_synapses + inh_synapses:
        g_var = _g_var_from_syn(syn)
        print(f"syn.g_var_parsed: {g_var}")
        conductance_vars.add(g_var)
    
    for g_var in conductance_vars:
        if g_var not in vars_to_record and hasattr(neurons, g_var):
            vars_to_record.append(g_var)
            print(f"Added {g_var} to recording variables")
        elif not hasattr(neurons, g_var):
            print(f"\033[91mWarning: {g_var} not found in neuron model\033[0m")
    
    print(f"Prep Simulation Results - Final vars_to_record: {vars_to_record}")
    
    print("Sorted Indices from least to greatest: ", sorted(record_indices)[:10])
    print(f"Recording {len(record_indices)} neurons")
    
    if priority_indices:
        print(f"Priority neurons (indices): {priority_indices[:5]}{'...' if len(priority_indices) > 5 else ''}")

    spike_mon = b2.SpikeMonitor(neurons, record=record_indices)
    state_mon = b2.StateMonitor(neurons, vars_to_record, record=record_indices)

    return spike_mon, state_mon, record_indices


if __name__ == "__main__":
    print("This module provides run_controlled_simulation function for Figure4.py")

