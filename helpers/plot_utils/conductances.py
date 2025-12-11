# helpers/plot_utils/conductances.py
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from program_constants import MAX_NEURONS
from .helpers import setup_simulation_figure, finalize_simulation_figure
from .helpers import _prepare_indep_plot_with_colors
import brian2 as b2


def plot_conductances_indep(
    state_mon, runtime, *,
    idx2id=None, neuron_names=None,
    positions=None, ensure_ids=None,
    max_neurons=MAX_NEURONS,
    manual_colors=None,
    **kwargs,
):
    """
    One-shot synaptic conductances (single panel) with manual color support.
    """
    positions, colours, labels = _prepare_indep_plot_with_colors(
        runtime, state_mon, idx2id, neuron_names,
        positions, ensure_ids, max_neurons, manual_colors
    )

    fig, axes = setup_simulation_figure(1)
    ax = axes[0]
    plot_conductances(
        ax, state_mon, colours,
        neuron_labels=labels,
        max_neurons=len(positions),
        positions=positions,
        **kwargs,
    )
    finalize_simulation_figure(fig, axes, runtime)
    return fig


def plot_conductances(
    ax, state_mon, neuron_colors, *,
    neuron_labels=None, max_neurons=MAX_NEURONS, positions=None
):
    """
    Generalised version of *plot_vnc_conductances*.
    """
    if positions is None:
        positions = list(range(len(state_mon.v)))
    positions = positions[:min(len(positions), max_neurons)]

    all_state_vars = []
    if hasattr(state_mon, 'record_variables'):
        all_state_vars = list(state_mon.record_variables)
    else:
        all_state_vars = [attr for attr in dir(state_mon) if not attr.startswith('_') and hasattr(getattr(state_mon, attr, None), 'shape')]
    
    all_g_vars = [var for var in all_state_vars if var.startswith('g_')]
    all_g_vars = list(set(all_g_vars))
    print("All g vars in plot_conductances: ", all_g_vars)
    
    if not all_g_vars:
        ax.text(0.5, 0.5, "No conductances found (General)",
                transform=ax.transAxes, ha="center", va="center")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("g (nS)")
        ax.set_title("Synaptic conductances")
        return ax

    conductance_styles = {}
    
    exc_vars = []
    inh_vars = []
    
    for var in all_g_vars:
        if "_i_" in var or var.endswith("_i") or "inh" in var.lower() or "cin" in var.lower() or any(inh_marker in var.lower() for inh_marker in ["gab", "glu"]):
            inh_vars.append(var)
        else:
            exc_vars.append(var)
    
    exc_vars = sorted(exc_vars)
    inh_vars = sorted(inh_vars)
    
    print(f"Excitatory vars: {exc_vars}")
    print(f"Inhibitory vars: {inh_vars}")
    
    available_exc_styles = ['-', '-.']
    available_inh_styles = ['--', ':']
    
    for i, var in enumerate(exc_vars):
        style_idx = i % len(available_exc_styles)
        conductance_styles[var] = {
            'linestyle': available_exc_styles[style_idx], 
            'alpha': 0.9,
            'label_suffix': '(exc)'
        }
    
    for i, var in enumerate(inh_vars):
        style_idx = i % len(available_inh_styles)
        conductance_styles[var] = {
            'linestyle': available_inh_styles[style_idx], 
            'alpha': 0.7,
            'label_suffix': '(inh)'
        }
    
    known_styles = {
        'g_e': {'linestyle': '-', 'alpha': 0.9, 'label_suffix': '(excitatory)'},
        'g_i': {'linestyle': '--', 'alpha': 0.9, 'label_suffix': '(inhibitory)'},
        'g_e_ac': {'linestyle': '-', 'alpha': 0.9, 'label_suffix': '(ACh)'},
        'g_ace': {'linestyle': '-', 'alpha': 0.9, 'label_suffix': '(ACh)'},
        'g_i_gab': {'linestyle': '--', 'alpha': 0.7, 'label_suffix': '(GABA)'},
        'g_gab': {'linestyle': '--', 'alpha': 0.7, 'label_suffix': '(GABA)'},
        'g_i_glu': {'linestyle': ':', 'alpha': 0.7, 'label_suffix': '(Glu)'},
        'g_glu': {'linestyle': ':', 'alpha': 0.7, 'label_suffix': '(Glu)'},
    }
    
    for var, style in known_styles.items():
        if var in all_g_vars:
            conductance_styles[var] = style

    legend_elements = []

    for i, pos in enumerate(positions):
        name = (neuron_labels[i]
                if neuron_labels and i < len(neuron_labels)
                else f'Neuron {state_mon.record[pos]}')
        
        for var_name in all_g_vars:
            var_data = getattr(state_mon, var_name)
            style = conductance_styles.get(var_name, {'linestyle': '-', 'alpha': 0.6, 'label_suffix': ''})
            
            ax.plot(state_mon.t/b2.ms, var_data[pos]/b2.nS,
                    color=neuron_colors[i],
                    linestyle=style['linestyle'],
                    alpha=style['alpha'])
        
        legend_elements.append(mpatches.Patch(color=neuron_colors[i], label=name))

    for var_name in all_g_vars:
        style = conductance_styles.get(var_name, {'linestyle': '-', 'alpha': 0.6, 'label_suffix': ''})
        label = f"{var_name} {style['label_suffix']}"
        legend_elements.append(
            plt.Line2D([0], [0], color='black', lw=2, 
                      linestyle=style['linestyle'], 
                      label=label)
        )
    
    ax.legend(handles=legend_elements, loc='upper right', ncol=2, fontsize='small')
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("g (nS)")
    ax.set_title("Synaptic conductances")
    return ax

