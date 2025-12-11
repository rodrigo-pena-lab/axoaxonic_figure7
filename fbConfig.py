import brian2 as b2

# -------------------------------------------------------------------------
#  Synaptic parameter templates  (units: Brian2 quantities)
# -------------------------------------------------------------------------
acetylcholine_syn_params = {
    "E":    0 * b2.mV,
    "tau_r": 0.2 * b2.ms,
    "tau_d": 1.1 * b2.ms,
    "J":    0.27 * b2.nS,
    "_source":  "Morphology & synapse topography, 2023",
    "link": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11071487/",
}

gaba_syn_params = {
    "tau_d": 5.4 * b2.ms,
    "J": 0.8 * b2.nS,
    "_source":  "GABA Rdl fast IPSCs, 2022",
    "link": "https://pmc.ncbi.nlm.nih.gov/articles/PMC6740792/",
    "E":    -60 * b2.mV,
}

glutamate_syn_params = {
    "J": 0.8 * b2.nS,
    "E":    -60 * b2.mV, 
    "tau_d": 5 * b2.ms,
    "_source":  "Bilateral synaptic inputs to lLNvs, 2021",
    "link": "https://pmc.ncbi.nlm.nih.gov/articles/PMC3125135/"
}

excitatory_syn_params = {
    "J": 0.7 * b2.nS,
    "E": 0 * b2.mV,
    "tau_d": 5 * b2.ms,
}

inhibitory_syn_params = {
    "J": 0.8 * b2.nS,
    "E": -70 * b2.mV,
    "tau_d": 5 * b2.ms,
}

co_excitatory_syn_params = {
    "J": 0.2 * b2.nS, 
    "E": 0 * b2.mV,
    "tau_d": 5 * b2.ms, 
}

co_inhibitory_syn_params = {
    "J": 0.8 * b2.nS, 
    "E": -70 * b2.mV,
    "tau_d": 5 * b2.ms, 
}

# -------------------------------------------------------------------------
#  Neuron Profiles from Churgin
# -------------------------------------------------------------------------
new_churgin_projection_neuron = {
    "V_rest":  -55 * b2.mV,
    "V_reset": -55 * b2.mV,
    "V_th":    -40 * b2.mV,
    "R_m":     300 * b2.Mohm,
    "C_m":      72 * b2.pF,
    "t_ref":     2 * b2.ms,
    "tau_d_ace": acetylcholine_syn_params["tau_d"],
    "tau_d_gab": gaba_syn_params["tau_d"],
    "tau_d_glu": glutamate_syn_params["tau_d"],
    "tau_d_unk": 5 * b2.ms,

    "E_ace":     acetylcholine_syn_params["E"],
    "E_gab":     gaba_syn_params["E"],
    "E_glu":     glutamate_syn_params["E"],
    "E_unk":     -60 * b2.mV,

    "J_ace": acetylcholine_syn_params["J"],
    "J_gab": gaba_syn_params["J"],
    "J_glu": glutamate_syn_params["J"],
    "J_unk": 0.1 * b2.nS,
    "link": "https://elifesciences.org/articles/90511"
}

churgin_projection_neuron = {
    "V_rest":  -55 * b2.mV,
    "V_reset": -55 * b2.mV,
    "V_th":    -40 * b2.mV,
    "R_m":     300 * b2.Mohm,
    "C_m":      72 * b2.pF,
    "t_ref":     2 * b2.ms,
    "tau_d_e_ac": acetylcholine_syn_params["tau_d"],
    "tau_d_i_gab": gaba_syn_params["tau_d"],
    "tau_d_i_glu": glutamate_syn_params["tau_d"],

    "E_e_ac":     acetylcholine_syn_params["E"],
    "E_i_gab":     gaba_syn_params["E"],
    "E_i_glu":     glutamate_syn_params["E"],

    "J_e_ac": acetylcholine_syn_params["J"],
    "J_i_gab": gaba_syn_params["J"],
    "J_i_glu": glutamate_syn_params["J"],
    "link": "https://elifesciences.org/articles/90511"
}
churgin_projection_neuron["tau_m"] = (
    churgin_projection_neuron["R_m"] * churgin_projection_neuron["C_m"]
)

# -------------------------------------------------------------------------
#  Registry
# -------------------------------------------------------------------------
flybrian_neuron_profiles = {
    "new_churgin_projection_neuron": new_churgin_projection_neuron,
    "churgin_projection_neuron": churgin_projection_neuron,
}

__all__ = [
    "acetylcholine_syn_params",
    "gaba_syn_params",
    "glutamate_syn_params",
    "new_churgin_projection_neuron",
    "flybrian_neuron_profiles",
]

