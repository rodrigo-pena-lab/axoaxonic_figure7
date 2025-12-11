# helpers/plot_utils/external_currents.py
from program_constants import MAX_NEURONS
from .helpers import setup_simulation_figure, finalize_simulation_figure
from .helpers import _prepare_indep_plot_with_colors
import brian2 as b2


def plot_external_currents_indep(
    state_mon, runtime, *,
    idx2id=None, neuron_names=None,
    positions=None, ensure_ids=None,
    max_neurons=MAX_NEURONS,
    manual_colors=None,
    **kwargs,
):
    """
    One-shot external current traces (single panel) with manual color support.
    """
    if not hasattr(state_mon, 'I_ext'):
        print("Warning: I_ext not recorded in StateMonitor")
        return None
    
    positions, colours, labels = _prepare_indep_plot_with_colors(
        runtime, state_mon, idx2id, neuron_names,
        positions, ensure_ids, max_neurons, manual_colors
    )

    fig, axes = setup_simulation_figure(1)
    ax = axes[0]
    
    plot_external_currents(
        ax, state_mon, colours,
        neuron_labels=labels,
        max_neurons=len(positions),
        positions=positions,
        **kwargs,
    )
    finalize_simulation_figure(fig, axes, runtime)
    return fig

def plot_external_currents(
    ax, state_mon, neuron_colors, *,
    neuron_labels=None, max_neurons=MAX_NEURONS, positions=None
):
    """
    Plot external current (I_ext) traces for specified neurons.
    """
    if not hasattr(state_mon, 'I_ext'):
        ax.text(0.5, 0.5, "I_ext not recorded", 
                transform=ax.transAxes, ha="center", va="center")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Current (nA)")
        ax.set_title("External currents")
        return ax
    
    if positions is None:
        positions = list(range(len(state_mon.I_ext)))
    positions = positions[:min(len(positions), max_neurons)]
    n_neurons = len(positions)

    for i, pos in enumerate(positions):
        label = (neuron_labels[i]
                 if neuron_labels and i < len(neuron_labels)
                 else f'Neuron {state_mon.record[pos]}')
        
        current_trace = state_mon.I_ext[pos] / b2.nA
        ax.plot(state_mon.t/b2.ms, current_trace,
                color=neuron_colors[i], label=label, linewidth=2)

    ax.set_ylabel('Current (nA)')
    ax.set_xlabel('Time (ms)')
    label = "neurons" if n_neurons > 1 else "neuron"
    ax.set_title(f'External currents (showing {n_neurons} {label})')
    
    if n_neurons <= 10:
        ax.legend(loc='upper right', fontsize='small')
    
    return ax

