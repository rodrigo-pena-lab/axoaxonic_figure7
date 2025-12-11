# helpers/plot_utils/membrane_potentials.py
from program_constants import MAX_NEURONS
from .helpers import (
    setup_simulation_figure,
    finalize_simulation_figure,
    _prepare_indep_plot_with_colors,
)
from fbConfig import new_churgin_projection_neuron
import brian2 as b2


def plot_membrane_potentials_indep(
    state_mon, runtime, *,
    idx2id=None, neuron_names=None,
    positions=None, ensure_ids=None,
    max_neurons=MAX_NEURONS, threshold=None,
    manual_colors=None,
    **kwargs,
):
    """
    One-shot Vₘ traces (single panel) with manual color support.
    """
    positions, colours, labels = _prepare_indep_plot_with_colors(
        runtime, state_mon, idx2id, neuron_names,
        positions, ensure_ids, max_neurons, manual_colors
    )
    if threshold is None:
        threshold = new_churgin_projection_neuron["V_th"]

    fig, axes = setup_simulation_figure(1)
    ax = axes[0]
    plot_membrane_potentials(
        ax, state_mon, colours,
        neuron_labels=labels,
        max_neurons=len(positions),
        threshold=threshold,
        positions=positions,
        **kwargs,
    )
    finalize_simulation_figure(fig, axes, runtime)
    return fig

def plot_membrane_potentials(
        ax, state_mon, neuron_colors, *,
        neuron_labels=None, max_neurons=MAX_NEURONS, threshold=None,
        positions=None, show_legend=True):
    """Plot membrane potentials for a subset of recorded neurons."""
    if positions is None:
        positions = list(range(len(state_mon.v)))
    positions = positions[:min(len(positions), max_neurons)]
    n_neurons = len(positions)

    for i, pos in enumerate(positions):
        label = (neuron_labels[i]
                 if neuron_labels and i < len(neuron_labels)
                 else f'Neuron {state_mon.record[pos]}')
        ax.plot(state_mon.t/b2.ms, state_mon.v[pos]/b2.mV,
                color=neuron_colors[i], label=label)

    if threshold is not None:
        ax.axhline(y=threshold/b2.mV, color='r', linestyle='--', label='Threshold')

    ax.set_ylabel('Voltage (mV)')
    label = "neurons" if n_neurons > 1 else "neuron"
    ax.set_title(f'Membrane potentials (showing {n_neurons} {label})')
    if n_neurons <= 10 and show_legend:
        ax.legend(loc='upper right', fontsize='small')
    return ax

