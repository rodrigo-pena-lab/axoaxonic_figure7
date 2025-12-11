# helpers/simulation_utils/helpers.py
from typing import Dict, List
import brian2 as b2

def validate_df_against_model(model_eqs: str, nt_types: List[str]) -> None:
    """
    Ensure that the neuron-model *equation string* contains a conductance
    variable for every transmitter occurring in *nt_types*.
    """
    missing = []
    for nt in nt_types:
        abbr = nt.lower()[:3]
        if f"g_{abbr}" not in model_eqs and abbr != "unk":
            missing.append(abbr)

    if missing:
        raise ValueError(
            "Neuron model is missing conductance variables for "
            f"{', '.join(missing)}"
        )

def map_synapses_to_exc_inh(
    synapses: List[b2.Synapses],
    nt_role_map: Dict[str, str] | None = None
) -> Dict[str, List[b2.Synapses]]:
    """
    Splits an *arbitrary* list of Synapses objects into 'exc', 'inh' and
    'unknown' groups according to *nt_role_map*.
    """
    if nt_role_map is None:
        nt_role_map = {}

    grouped = {"exc": [], "inh": [], "unknown": []}

    for syn in synapses:
        role = nt_role_map.get(getattr(syn, "nt_type", "unknown").lower(), "unknown")
        grouped[role].append(syn)

    return grouped

def _g_var_from_syn(syn: b2.Synapses) -> str:
    """
    Parse the first conductance variable (g_*) mentioned in *syn.on_pre*.
    Falls back to 'g_e' if nothing can be found.
    """
    if not hasattr(syn, 'g_name'):
        raise ValueError("g_name is not found for synapse")
    print("syn.g_name: ", syn.g_name)
    return syn.g_name

