# helpers/simulation_utils/execution.py
from typing import List, Any
import brian2 as b2
import pandas as pd
from .inputs import create_selective_background_drive
from ..df_utils import find_connected_neurons

def execute_simulation(
    neurons: b2.NeuronGroup,
    exc_synapses: List[b2.Synapses],
    inh_synapses: List[b2.Synapses],
    spike_mon: b2.SpikeMonitor,
    state_mon: b2.StateMonitor,
    runtime: b2.Quantity,
    *,
    stim_pair: tuple[b2.PoissonGroup | None, b2.Synapses | None] = ((None, None), (None, None)),
    silence_pair: tuple[b2.PoissonGroup | None, b2.Synapses | None] = ((None, None), (None, None)),
    background_drive_rate: b2.Quantity = 30 * b2.Hz,
    background_drive_weight: b2.Quantity = 5 * b2.nS,
    background_exclude_indices: List[int] = None,
    record_indices: List[int] = None,
    silence_indices: List[int] = None,
    stimulate_indices: List[int] = None,
    report_progress: str = 'text',
    additional_objects: List[Any] = None,
) -> b2.Network:
    """
    Assemble and execute a Brian2 network simulation.
    """
    N = len(neurons)
    
    network_objects = [neurons, spike_mon, state_mon]
    
    for syn in exc_synapses + inh_synapses:
        network_objects.append(syn)
    
    (stim_pg, stim_syn), (sil_pg, sil_syn) = stim_pair, silence_pair
    
    if stim_pg is not None:
        network_objects.extend([stim_pg, stim_syn])
    if sil_pg is not None:
        network_objects.extend([sil_pg, sil_syn])
    
    if exc_synapses and background_drive_rate > 0:
        background_drive = create_selective_background_drive(
            neurons=neurons,
            exc_synapses=exc_synapses,
            exclude_indices=background_exclude_indices,
            rate=background_drive_rate,
            weight=background_drive_weight
        )
        
        if background_drive is not None:
            if isinstance(background_drive, tuple):
                network_objects.extend(background_drive)
            else:
                network_objects.append(background_drive)
    
    if additional_objects:
        network_objects.extend(additional_objects)
    
    print(f"Running simulation for {runtime} on {N} neurons...")
    if record_indices:
        print("Sorted Indices from least to greatest: ", sorted(record_indices)[:10])
        print(f"Recording {len(record_indices)} neurons")
    
    if silence_indices:
        print(f"Silenced neurons (indices): {silence_indices[:5]}{'...' if len(silence_indices) > 5 else ''}")
    if stimulate_indices:
        print(f"Stimulated neurons (indices): {stimulate_indices[:5]}{'...' if len(stimulate_indices) > 5 else ''}")
    
    net = b2.Network(network_objects)
    net.run(runtime, report=report_progress)
    print("...done!")
    
    return net

def collect_ensure_ids(
    df: pd.DataFrame,
    *,
    target_id: int = None,
    silence_ids: List[int] = None,
    stimulate_ids: List[int] = None,
    circuit_mode: str = None,
    priority_ids: List[int] = None,
) -> List[int]:
    """
    Collect all important neuron IDs that should be ensured in the network.
    """
    ensure_ids = priority_ids.copy()
    
    if target_id is not None:
        ensure_ids.append(target_id)
    
    if silence_ids:
        ensure_ids.extend(silence_ids)
    if stimulate_ids:
        ensure_ids.extend(stimulate_ids)
    
    if target_id is not None and circuit_mode is not None:
        results = find_connected_neurons(df, target_id)
        if circuit_mode == "pre":
            ensure_ids.extend(results["pre_neurons"])
        elif circuit_mode == "post":
            ensure_ids.extend(results["post_neurons"])
        elif circuit_mode in ["target", "all"]:
            ensure_ids.extend(results["all_connected_ids"])
        else:
            print(f"⚠️  Unknown circuit_mode: {circuit_mode}")
    
    ensure_ids = list(set(ensure_ids))
    
    return ensure_ids

