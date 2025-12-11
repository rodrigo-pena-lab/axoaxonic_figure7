import brian2 as b2
import numpy as np

# Enable debugging as suggested in the forum
b2.prefs.codegen.target = 'numpy'  # Use Python instead of Cython
b2.prefs.codegen.loop_invariant_optimisations = False  # Turn off optimizations
np.seterr(all='raise', under='ignore')  # Catch division by zero but ignore underflow


neuron_models = {
    "LIF": '''
        dv/dt = (-(v - V_rest) / tau_m) : volt (unless refractory)
        ''',
    "cotransmission_general": '''
  
        dv/dt = (
        -(v - V_rest) / tau_m + 
            (
                g_exc * (E_exc - v) +
                g_inh * (E_inh - v) +
                g_cex * (E_exc - v) +
                g_cin * (E_inh - v)
            ) / C_m
        ) : volt (unless refractory)

        dg_exc/dt = -g_exc / tau_d_exc : siemens
        dg_inh/dt = -g_inh / tau_d_inh : siemens
        
        dg_cex/dt = -g_cex / tau_d_cex : siemens
        dg_cin/dt = -g_cin / tau_d_cin : siemens

        tau_m : second
        t_ref : second
        ''',
    "cotransmission": '''
  
        dv/dt = (
        -(v - V_rest) / tau_m + 
            (
                g_e * (E_e - v) +
                g_e_c * (E_e - v) +
                g_i_c * (E_i - v)
            ) / C_m
        ) : volt (unless refractory)

        dg_e/dt = -g_e / tau_d_e : siemens
        
        dg_e_c/dt = -g_e_c / tau_d_e_c : siemens
        dg_i_c/dt = -g_i_c / tau_d_i_c : siemens
        ''',
    "conductance_based": '''
        dv/dt = (-(v - V_rest) / tau_m + (g_e * (E_e - v) + g_i * (E_i - v)) / C_m) : volt (unless refractory)
        dg_e/dt = -g_e / tau_d_e : siemens
        dg_i/dt = -g_i / tau_d_i : siemens
        ''',
    "vnc_ace_gab_glu": '''
        dv/dt = (
            -(v - V_rest) / tau_m + 
                (g_ace * (E_ace - v) +
                g_gab * (E_gab - v) + 
                g_glu * (E_glu - v)
            ) / C_m
            + I_ext / C_m
        ) : volt (unless refractory)

        dg_ace/dt = -g_ace / tau_d_ace : siemens
        dg_gab/dt = -g_gab / tau_d_gab : siemens
        dg_glu/dt = -g_glu / tau_d_glu : siemens

        I_ext : amp
        tau_m : second
    ''',
    "vnc_ac_gab_glu": '''
            dv/dt = (
                -(v - V_rest) / tau_m + 
                    (g_e_ac * (E_e_ac - v) +
                    g_i_gab * (E_i_gab - v) + 
                    g_i_glu * (E_i_glu - v)
                ) / C_m
            ) : volt (unless refractory)

            dg_e_ac/dt = -g_e_ac / tau_d_e_ac : siemens
            dg_i_gab/dt = -g_i_gab / tau_d_i_gab : siemens
            dg_i_glu/dt = -g_i_glu / tau_d_i_glu : siemens
        ''',
    "current_based": '''
            dv/dt = (-(v - V_rest) + I_syn) / tau_m : volt (unless refractory)
            I_syn = I_e + I_i : amp
            I_e : amp
            I_i : amp
        ''',
    "Brunel": '''
        dv/dt = -v/tau_m : volt (unless refractory)
        ''',
    "hodgkin_huxley": '''
        dv/dt = (-g_na*(m**3)*h*(v-ENa) - g_kd*(n**4)*(v-EK) - gl*(v-El) + I_ext + I_syn)/Cm : volt

        # Synaptic current (our addition to the working model)
        I_syn = g_ace*(E_ace - v) + g_gab*(E_gab - v) + g_glu*(E_glu - v) : amp

        dm/dt = alpham * (1-m) - betam * m : 1
        dh/dt = alphah * (1-h) - betah * h : 1
        dn/dt = alphan * (1-n) - betan * n : 1

        alpham = 0.32*(mV**-1)*(13.*mV-v+VT)/(exp((13.*mV-v+VT)/(4.*mV))-1.)/ms : Hz
        betam = 0.28*(mV**-1)*(v-VT-40.*mV)/(exp((v-VT-40.*mV)/(5.*mV))-1.)/ms : Hz

        alphah = 0.128*exp((17.*mV-v+VT)/(18.*mV))/ms : Hz
        betah = 4./(1+exp((40.*mV-v+VT)/(5.*mV)))/ms : Hz

        alphan = 0.032*(mV**-1)*(15.*mV-v+VT)/(exp((15.*mV-v+VT)/(5.*mV))-1.)/ms : Hz
        betan = 0.5*exp((10.*mV-v+VT)/(40.*mV))/ms : Hz

        # Synaptic conductance dynamics
        dg_ace/dt = -g_ace / tau_d_ace : siemens
        dg_gab/dt = -g_gab / tau_d_gab : siemens
        dg_glu/dt = -g_glu / tau_d_glu : siemens

        I_ext : amp
    '''
}

def get_neuron_model(model_type: str):
    if model_type not in neuron_models:
        raise ValueError(f"Unknown model type: {model_type}")
    return neuron_models[model_type]

def create_neuron_group(N, model_type='LIF', **params):
    if model_type == 'LIF':
        neuron_eqs = get_neuron_model('LIF')
    elif model_type == 'cotransmission_general':
        neuron_eqs = get_neuron_model('cotransmission_general')
        return b2.NeuronGroup(N, neuron_eqs,
                        threshold='v > V_th',
                        reset='v = V_reset',
                        refractory='t_ref',
                        method='euler',
                        namespace=params)
    elif model_type == 'cotransmission':
        neuron_eqs = get_neuron_model('cotransmission')
        return b2.NeuronGroup(N, neuron_eqs,
                        threshold='v > V_th',
                        reset='v = V_reset',
                        refractory='t_ref',
                        method='euler',
                        namespace=params)
    elif model_type == 'conductance_based':
        neuron_eqs = get_neuron_model('conductance_based')
        return b2.NeuronGroup(N, neuron_eqs,
                        threshold='v > V_th',
                        reset='v = V_reset',
                        refractory='t_ref',
                        method='euler',
                        namespace=params)
    elif model_type == 'vnc_ace_gab_glu':
        neuron_eqs = get_neuron_model('vnc_ace_gab_glu')
        return b2.NeuronGroup(N, neuron_eqs,
                        threshold='v > V_th',
                        reset='v = V_reset',
                        refractory='t_ref',
                        method='euler',
                        namespace=params)
    elif model_type == 'vnc_ac_gab_glu':
        neuron_eqs = get_neuron_model('vnc_ac_gab_glu')
        return b2.NeuronGroup(N, neuron_eqs,
                        threshold='v > V_th',
                        reset='v = V_reset',
                        refractory='t_ref',
                        method='euler',
                        namespace=params)
    elif model_type == 'current_based':
        neuron_eqs = get_neuron_model('current_based')
        return b2.NeuronGroup(N, neuron_eqs,
                        threshold='v > V_th',
                        reset='v = V_reset',
                        refractory='t_ref',
                        method='euler',
                        namespace=params)
    elif model_type == 'Brunel':
        neuron_eqs = get_neuron_model('Brunel')
    elif model_type == 'hodgkin_huxley':
        neuron_eqs = get_neuron_model('hodgkin_huxley')
        integration_method = params.get('integration_method', 'euler')
        
        v_max = params.get('v_max', 10)
        
        neurons = b2.NeuronGroup(
            N, neuron_eqs,
            threshold=f'v > {v_max}*mV',
            refractory=f'v > {v_max}*mV',
            method=integration_method,
            namespace=params
        )
        
        neurons.v = params.get('El', -65*b2.mV)
        neurons.m = 0.05
        neurons.h = 0.6
        neurons.n = 0.32
        
        return neurons
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return b2.NeuronGroup(N, neuron_eqs,
                          threshold='v > V_th',
                          reset='v = V_reset',
                          refractory='t_ref',
                          method='exact',
                          namespace=params)

__all__ = ['create_neuron_group', 'get_neuron_model', 'neuron_models']

