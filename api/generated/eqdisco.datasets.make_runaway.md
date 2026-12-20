> Synthetic thermal-runaway data labeled by the Semenov criterion. A first-order exothermic reaction in a cooled vessel runs away when the Semenov number exceeds 1/e,

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.datasets.make_runaway.html

# eqdisco.datasets.make_runaway

eqdisco.datasets.make_runaway(*n=600*, *random_state=0*, *label_noise=0.0*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/datasets.html#make_runaway)

Synthetic thermal-runaway data labeled by the Semenov criterion.

A first-order exothermic reaction in a cooled vessel runs away when the Semenov number exceeds $1/e$,

$$
\Psi = \frac{\Delta H\,k_0\,c_0\,V\,E}{U A\,R\,T_0^2}\,e^{-E/(R T_0)} > e^{-1},
$$

a classical critical equation of process safety (Semenov, 1928). The variables are the coolant temperature `T0` (K), the initial concentration `c0` (mol/m3) and the heat-transfer capacity `UA` (W/K); the other constants are fixed. Returns the features and labels (1 = runaway).

## Examples using `eqdisco.datasets.make_runaway`

!

[A critical equation for reactor runaway](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/07_beyond/plot_26_runaway_classifier.html)

A critical equation for reactor runaway
