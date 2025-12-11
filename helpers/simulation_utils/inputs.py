# helpers/simulation_utils/inputs.py
from typing import Dict, List
import brian2 as b2
from .helpers import _g_var_from_syn

def create_controlled_input_indices(
    *, 
    id2idx: Dict[int, int],
    silence_ids: List[int] | None = None,
    stimulate_ids: List[int] | None = None,
) -> tuple[list[int], list[int]]:
    """
    Map neuPrint IDs → model indices for silencing & stimulation.
    """
    silence_indices, stimulate_indices = [], []

    if silence_ids:
        missing = [nid for nid in silence_ids if nid not in id2idx]
        if missing:
            print(f"⚠️  Silence IDs not found: {missing}")
        silence_indices = [id2idx[n] for n in silence_ids if n in id2idx]

    if stimulate_ids:
        missing = [nid for nid in stimulate_ids if nid not in id2idx]
        if missing:
            print(f"⚠️  Stimulate IDs not found: {missing}")
        stimulate_indices = [id2idx[n] for n in stimulate_ids if n in id2idx]

    return silence_indices, stimulate_indices

def create_selective_background_drive(
    neurons: b2.NeuronGroup,
    exc_synapses: List[b2.Synapses],
    *,
    exclude_indices: List[int] = None,
    rate: b2.Quantity = 30 * b2.Hz,
    weight: b2.Quantity = 5 * b2.nS,
) -> b2.PoissonInput | None:
    """
    Create background drive that excludes specific neurons.
    """
    if not exc_synapses:
        return None
        
    g_exc = _g_var_from_syn(exc_synapses[0])
    
    if not exclude_indices:
        return b2.PoissonInput(neurons, g_exc, N=1, rate=rate, weight=weight)
    
    N = len(neurons)
    included_indices = [i for i in range(N) if i not in exclude_indices]
    
    if not included_indices:
        print("⚠️  All neurons excluded from background drive!")
        return None
    
    print(f"Background drive: {len(included_indices)}/{N} neurons "
          f"(excluding {len(exclude_indices)} neurons)")
    
    poisson_group = b2.PoissonGroup(1, rate)
    synapses = b2.Synapses(poisson_group, neurons,
                          model="w : siemens",
                          on_pre=f"{g_exc} += w")
    
    synapses.connect(i=0, j=included_indices)
    synapses.w = weight
    
    return (poisson_group, synapses)

def create_external_current_controller(
    neurons: b2.NeuronGroup,
    *,
    external_indices: list[int],
    external_amplitude: b2.Quantity,
    schedule: list[tuple[float, float]] | None = None,
) -> b2.NetworkOperation | None:
    """
    Create a NetworkOperation that directly controls I_ext for specified neurons.
    """
    if not external_indices:
        print("No external indices provided - returning None")
        return None
    
    print(f"Setting up external current controller for indices: {external_indices}")
    print(f"Amplitude: {external_amplitude}")
    print(f"Schedule: {schedule}")
        
    def update_external_current(t):
        current_time_ms = float(t / b2.ms)
        
        target_current = 0 * b2.nA
        
        if schedule:
            for start_ms, stop_ms in schedule:
                if start_ms <= current_time_ms < stop_ms:
                    target_current = external_amplitude
                    break
        else:
            target_current = external_amplitude
            
        for idx in external_indices:
            neurons.I_ext[idx] = target_current
    
    return b2.NetworkOperation(update_external_current, dt=0.1*b2.ms)

def create_controlled_inputs(
    neurons: b2.NeuronGroup,
    *,
    exc_synapses: List[b2.Synapses],
    inh_synapses: List[b2.Synapses],
    stimulate_indices: list[int],
    silence_indices: list[int],
    stim_rate: b2.Quantity,
    stim_weight: b2.Quantity,
    silence_rate: b2.Quantity,
    silence_weight: b2.Quantity,
) -> tuple[
        tuple[b2.PoissonGroup | None, b2.Synapses | None],
        tuple[b2.PoissonGroup | None, b2.Synapses | None],
]:
    """
    Build (PoissonGroup, Synapses) pairs for the two controlled inputs.
    """
    stim_pair = (None, None)
    if stimulate_indices and exc_synapses:
        g_exc = _g_var_from_syn(exc_synapses[0])
        pg = b2.PoissonGroup(len(stimulate_indices), stim_rate)
        syn = b2.Synapses(pg, neurons, model="w : siemens", on_pre=f"{g_exc} += w")
        syn.connect(i=range(len(stimulate_indices)), j=stimulate_indices)
        syn.w = stim_weight
        stim_pair = (pg, syn)

    sil_pair = (None, None)
    if silence_indices and inh_synapses:
        g_inh = _g_var_from_syn(inh_synapses[0])
        pg = b2.PoissonGroup(len(silence_indices), silence_rate)
        syn = b2.Synapses(pg, neurons, model="w : siemens", on_pre=f"{g_inh} += w")
        syn.connect(i=range(len(silence_indices)), j=silence_indices)
        syn.w = silence_weight
        sil_pair = (pg, syn)

    return stim_pair, sil_pair

def setup_controlled_simulation(
    neurons: b2.NeuronGroup,
    exc_synapses: List[b2.Synapses],
    inh_synapses: List[b2.Synapses],
    *,
    id2idx: Dict[int, int],
    silence_ids: List[int] = None,
    stimulate_ids: List[int] = None,
    stim_rate: b2.Quantity = 10*b2.Hz,
    stim_weight: b2.Quantity = 10*b2.nS,
    silence_rate: b2.Quantity = 20*b2.Hz,
    silence_weight: b2.Quantity = 50*b2.nS,
):
    """
    Build the Poisson inputs used for *controlled* stimulation/silencing.
    """
    silence_indices, stim_indices = create_controlled_input_indices(
        id2idx=id2idx,
        silence_ids=silence_ids,
        stimulate_ids=stimulate_ids,
    )

    (stim_pg, stim_syn), (sil_pg, sil_syn) = create_controlled_inputs(
        neurons=neurons,
        exc_synapses=exc_synapses,
        inh_synapses=inh_synapses,
        stimulate_indices=stim_indices,
        silence_indices=silence_indices,
        stim_rate=stim_rate,
        stim_weight=stim_weight,
        silence_rate=silence_rate,
        silence_weight=silence_weight,
    )

    if stim_indices:
        print(f"Preparing to stimulate {len(stim_indices)} neurons")
    if silence_indices:
        print(f"Preparing to silence   {len(silence_indices)} neurons")

    return (
        stim_indices,
        silence_indices,
        stim_syn,
        sil_syn,
        stim_pg,
        sil_pg,
    )

def dispose_controlled_inputs(
    net: b2.Network | None,
    stim_pair: tuple[b2.PoissonGroup | None, b2.Synapses | None] = (None, None),
    sil_pair:  tuple[b2.PoissonGroup | None, b2.Synapses | None] = (None, None),
):
    """
    Functionally disables previously-added stimulation/silencing objects.
    """
    pairs_to_process = []
    if stim_pair is not None:
        pairs_to_process.append(stim_pair)
    if sil_pair is not None:
        pairs_to_process.append(sil_pair)
    
    for pg, syn in pairs_to_process:
        if syn is not None:
            syn.w = 0 * b2.nS

