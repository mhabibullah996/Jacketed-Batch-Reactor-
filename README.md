# Pressure Safety, Heat Recovery and Economics of a Jacketed Batch Reactor

**CHE-226 Programming and Data Science for Chemical Engineers: semester project**
**Ontology unit:** KA-08 / KU-08.03 Non-Isothermal Reactor Operation (supporting: KU-08.01, KU-10.02, KU-06.06, KU-01.08)

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/mhabibullah996/Jacketed-Batch-Reactor-/main?urlpath=notebooks%2FReactor_Safety_Presentation.ipynb)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mhabibullah996/Jacketed-Batch-Reactor-/blob/main/Reactor_Safety_Presentation.ipynb)

## What the project does

An exothermic reaction runs in a sealed, jacketed 100 L batch reactor. As the liquid heats up, the air above it expands and more water evaporates, so the pressure rises. A proportional controller cools the jacket harder as the pressure climbs, and a rupture disc fails at 180 kPa.

The code:

1. simulates one batch by solving the mole and energy balances with SciPy, with the headspace pressure from the ideal gas law plus water vapour (Antoine equation);
2. compares controller gains and finds which ones keep the pressure below 180 kPa;
3. stores the heat removed by the jacket in a hot-water tank and uses it to preheat the next batch;
4. checks the model against hand calculations, an exact solution and literature values;
5. runs 99 batches over a grid of feed temperatures and controller gains and maps the safe region;
6. trains a k-NN classifier on 500 simulated batches so it can predict "safe" or "breach" for any setting;
7. estimates the payback time of the heat-recovery system;
8. asks the user for a feed temperature and gain and prints the k-NN prediction.

The reaction is chosen from a small library (acetic anhydride hydrolysis by default, or thiosulfate oxidation by hydrogen peroxide).

## Main results (acetic anhydride hydrolysis, feed at 315 K)

| Result | Value |
|---|---|
| Heat released at mixing vs largest jacket duty | 157.7 kW vs 60 kW |
| Peak pressure with no control | 186.3 kPa, breach after 1.3 min |
| Peak pressure with Kp = 1 W/Pa | 168.4 kPa, safe |
| Safe settings found by the sweep | all gains up to 310 K; Kp ≥ 0.4 W/Pa at 315 K; none at 325 K or above |
| Feed preheating supplied by recovered heat | 96 % (6.80 of 7.11 MJ) |
| k-NN test accuracy | 96.0 % (2 missed breaches out of 56) |
| Payback of the heat-recovery system | 17.6 years |
| Validation (energy balance, ODE solver, Antoine) | within 0.01 %; rate constant 11.3 % from an independent value |

## How to run

The code runs top to bottom without errors, either as the notebook or as the `.py` files. GitHub only stores the code; to run it, use one of these options.

**Option 1: in the browser, nothing to install (Binder).** Click the **Binder** badge above. Binder builds an environment from `requirements.txt` and opens the notebook (the first build takes a few minutes). Then choose *Run → Run All Cells*, or click the RISE button to present it as a slideshow.

**Option 2: Google Colab.** Click the **Open in Colab** badge, then *Runtime → Run all*.

**Option 3: on your own computer.**
```bash
git clone https://github.com/mhabibullah996/Jacketed-Batch-Reactor-.git
cd Jacked-Batch-Reactor-
pip install -r requirements.txt

python src/main.py                            # runs all 8 sections as scripts
jupyter notebook Reactor_Safety_Presentation.ipynb   # or open the notebook
```
Run the commands from the repository folder, so the results are saved in `data/`.

**What you will be asked:**
1. The reaction name: type `acetic anhydride hydrolysis`. A misspelt name is asked again.
2. In Section 8, a feed temperature (K) and a controller gain (W/Pa), for example `315` and `0.2`. Press **Enter** on an empty line to stop.

Each figure opens in its own window when running the `.py` files; close it to continue. A full run takes about a minute.

## Repository structure

```
Jacked-Batch-Reactor-/
├── README.md                            this file
├── requirements.txt                     Python packages (used by pip and Binder)
├── Reactor_Safety_Presentation.ipynb    the whole project as a notebook and RISE slideshow
├── src/                                 the same code as Python files, one per section
│   ├── main.py                          runs Sections 1 to 8 in order
│   ├── s1_reaction_library.py
│   ├── s2_reactor_model.py
│   ├── s3_heat_recovery.py
│   ├── s4_validation.py
│   ├── s5_parameter_sweep.py
│   ├── s6_machine_learning.py
│   ├── s7_economics.py
│   └── s8_predict.py
└── data/                                created when the code runs
    ├── sweep_results.csv                99 grid runs (Section 5)
    └── ml_dataset.csv                   500 random runs used to train & test k-NN (Section 6)
```

Each section file starts with `from <previous section> import *`, so it can use the variables, functions and results of the sections before it. Running any section file on its own first runs every earlier section.

## Team and contributions

| Section | File | Member |
|---|---|---|
| 1. Reaction library and initial conditions | `s1_reaction_library.py` | Muhammad Ibrahim |
| 2. Reactor model and pressure controller | `s2_reactor_model.py` | Muhammad Habibullah |
| 3. Heat recovery and feed preheating | `s3_heat_recovery.py` | Ifra Asim |
| 4. Validation | `s4_validation.py` | Aman Gul |
| 5. Parameter sweep and safety map | `s5_parameter_sweep.py` | Fouad Idrees |
| 6. Machine learning (k-NN) | `s6_machine_learning.py` | Sayed Abbas |
| 7. Economics | `s7_economics.py` | Muhammad Habibullah |
| 8. Ask the model: will it breach? | `s8_predict.py` | Sayed Abbas |

Each member committed their own file; the commit history shows who wrote which part.

## Model and assumptions

| Equation | Used in | Reference |
|---|---|---|
| Arrhenius: k = A exp(−Ea/RT); rate r = k C_A^a C_B^b | Sections 1, 2 | [7] |
| Mole balances: dC_A/dt = −r, dC_B/dt = −ν_B r | Section 2 | [7] |
| Energy balance: ρ Cp V dT/dt = (−ΔH) r V − Q | Section 2 | [7] |
| Adiabatic temperature rise: ΔT_ad = (−ΔH) C_A0 / (ρ Cp) | Sections 1, 4 | [7] |
| Headspace pressure: P = n R T / V_head + P_sat(T) (ideal gas, Dalton's law) | Section 2 | [8] |
| Antoine equation: log10 P_sat = a − b/(c + T) | Sections 1, 4 | [6] |
| Proportional controller: Q = Kp (P − P_set), limited to 0 ≤ Q ≤ min(Q_max, UA (T − T_cool)) | Section 2 | [9] |
| Storage tank: T_st = T_amb + η ∫Q dt / (m Cp) | Section 3 | [8] |
| Exact isothermal solution: C_A = C_A0 e^(−kt) | Section 4 | [7] |
| k-NN classification with standardised inputs | Sections 6, 8 | [11], lecture T15 |

**Assumptions:**
- The liquid is perfectly mixed and has the density, heat capacity and vapour pressure of water.
- The liquid and headspace volumes are constant.
- The headspace gas is ideal and at the liquid temperature.
- The jacket is lumped (one UA, one Q_max).
- Values marked `[design choice]` in the code (vessel size, pressure limit, setpoint, jacket, storage tank, efficiencies) are our own choices for a small pilot reactor, not literature values.

## References

Numbers in square brackets are used in the code comments, for example `# activation energy, J/mol [1]`.

1. Haji, S. and Erkey, C. (2005). Kinetics of hydrolysis of acetic anhydride by in-situ FTIR spectroscopy. *Chemical Engineering Education* 39(1), 56–61. (A and Ea for acetic anhydride hydrolysis.)
2. NIST Chemistry WebBook, SRD 69: acetic anhydride, reaction thermochemistry data (Conn, Kistiakowsky et al., 1942). (ΔH = −58.4 kJ/mol.)
3. Eldridge, J.W. and Piret, E.L. (1950). Continuous-flow stirred-tank reactor systems. *Chemical Engineering Progress* 46, 290. (Independent k at 25 °C, as quoted in [1].)
4. Frede, T.A., Greive, M. and Kockmann, N. (2022). Measuring kinetics in flow using isoperibolic flow calorimetry. *Reactions* 3(4), 525–536. doi:10.3390/reactions3040035. (Thiosulfate–H2O2 kinetics, ΔH and stoichiometry.)
5. Lu, Y., Gao, Q., Xu, L., Zhao, Y. and Epstein, I.R. (2010). Oxygen–sulfur species distribution and kinetic analysis in the hydrogen peroxide–thiosulfate system. *Inorganic Chemistry* 49(13), 6026–6034. doi:10.1021/ic100573a. (Independent k for thiosulfate.)
6. Antoine constants for water. Low range (A = 8.07131, B = 1730.63, C = 233.426, 1–100 °C): Green, D.W. and Perry, R.H. (eds.) *Perry's Chemical Engineers' Handbook*, McGraw-Hill, Table 13-4 "Antoine Vapor-Pressure Constants", abstracted from Gmehling, J. and Onken, U., *Vapor-Liquid Equilibrium Data Collection*, DECHEMA Chemistry Data Series. High range (A = 8.14019, B = 1810.94, C = 244.485, 99–374 °C): tabulated with the low-range set in "Antoine equation", Wikipedia, https://en.wikipedia.org/wiki/Antoine_equation (accessed December 2026).
7. Fogler, H.S. *Elements of Chemical Reaction Engineering*. Pearson. (Arrhenius equation, batch-reactor mole and energy balances, integrated rate laws, adiabatic temperature rise.)
8. Felder, R.M., Rousseau, R.W. and Bullard, L.G. *Elementary Principles of Chemical Processes*. Wiley. (Ideal gas law, Dalton's law, sensible-heat energy balances, gas constant, properties of water.)
9. Seborg, D.E., Edgar, T.F., Mellichamp, D.A. and Doyle, F.J. *Process Dynamics and Control*. Wiley. (Proportional control with output limits.)
10. Virtanen, P. et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods* 17, 261–272. (solve_ivp with the implicit Radau method.)
11. Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research* 12, 2825–2830. (KNeighborsClassifier, StandardScaler, train_test_split, confusion_matrix.)
12. National Electric Power Regulatory Authority (NEPRA) (2026). Decision of the Authority on the motion of the Federal Government, uniform tariff for calendar year 2026, dated 12 January 2026. https://nepra.org.pk/tariff/Tariff/Ex-WAPDA%20DISCOS/2026/Decision%20of%20the%20Authority%20Motion%20of%20Federal%20Govt.%201004-23%20dated%2012.01.2026.PDF (national average tariff Rs 33.38/kWh for CY2026; also reported by Dawn, 2026: https://www.dawn.com/news/amp/1965745). Note: this is the national average base tariff, used here as the price of the heat we no longer buy.


Data: `data/sweep_results.csv` and `data/ml_dataset.csv` are generated by our own simulation; no external dataset is used.
