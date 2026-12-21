"""
Section 1 - Reaction library and initial conditions
Owner: Muhammad Ibrahim

Stores the reactions as dictionaries, asks the user which one is running, sets the vessel,
controller and storage-tank values, and works out the starting state and two hand calculations
(initial heat release and adiabatic temperature rise).

References used here (full list in README.md):
  [1] Haji & Erkey (2005)  [2] NIST WebBook  [3] Eldridge & Piret (1950)
  [4] Frede, Greive & Kockmann (2022)  [5] Lu et al. (2010)  [6] Antoine constants  [7] Fogler

Run the whole project from the repository folder with:   python src/main.py
Running this file on its own also works: it first runs every earlier section it imports.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, cumulative_trapezoid   # ODE solver
import pandas as pd

reactions = {}

reactions["acetic anhydride hydrolysis"] = {
    "equation": "(CH3CO)2O + H2O -> 2 CH3COOH",
    "A": 5.317e6,          # pre-exponential factor, 1/s (3.19e8 1/min)            [1]
    "Ea": 53408,           # activation energy, J/mol                              [1]
    "dH": -58400,          # heat released per mol of A, J/mol                     [2]
    "order_A": 1,          # first order in anhydride
    "order_B": 0,          # water is in large excess, so its concentration does not matter
    "nu_B": 1,             # 1 mol water per mol anhydride
    "gas_yield": 0.0,      # no gas is made
    "conc_A": 7300,        # mol/m3 in feed A (anhydride side), 3650 mol/m3 after mixing
    "conc_B": 73000,       # mol/m3 in feed B (water side), 10x excess
    "k_lit": 2.633e-3,     # 1/s, independent measurement at 25 C, used to check our k   [3]
    "source": "Haji & Erkey (2005) Chem. Eng. Educ. 39(1) 56 for A and Ea; "
              "NIST WebBook (Conn et al. 1942) for dH; Eldridge & Piret (1950) for k_lit",
}

reactions["thiosulfate oxidation by h2o2"] = {
    "equation": "Na2S2O3 + 2 H2O2 -> 1/2 Na2S3O6 + 1/2 Na2SO4 + 2 H2O",
    "A": 2.6e6,            # pre-exponential factor, m3/(mol s)                    [4]
    "Ea": 62200,           # activation energy, J/mol                              [4]
    "dH": -594300,         # heat released per mol of thiosulfate, J/mol           [4]
    "order_A": 1,
    "order_B": 1,
    "nu_B": 2,             # 2 mol H2O2 per mol thiosulfate                        [4]
    "gas_yield": 0.0,
    "conc_A": 1000,        # mol/m3 thiosulfate in feed A, 500 mol/m3 after mixing
    "conc_B": 2000,        # mol/m3 H2O2 in feed B, 1000 mol/m3 after mixing
    "k_lit": 2.5e-5,       # m3/(mol s) at 25 C                                    [5]
    "source": "Frede, Greive & Kockmann (2022) Reactions 3(4) 525 for A, Ea, dH; "
              "Lu et al. (2010) Inorg. Chem. 49 6026 for k_lit",
}

names = list(reactions)
chosen = input(f"Enter the reaction {names}: ").strip().lower()
while chosen not in reactions:                       # keep asking until the name is in the library
    print("Reaction not found. Choose one of:", names)
    chosen = input("Enter the reaction: ").strip().lower()
rxn = reactions[chosen]

R = 8.314            # gas constant, J/(mol K)                                   [8]

V_head = 0.3          # empty space above the liquid, m3                         [design choice]
P0 = 101325           # starting pressure, Pa (1 atm)
P_max = 180000        # safety limit, Pa (180 kPa, rupture disc)                 [design choice]
P_set = 110000        # controller setpoint, Pa: below it no cooling             [design choice]
Q_max = 60000         # maximum jacket cooling capacity, W                       [design choice]
UA = 5000             # jacket heat-transfer capacity, W/K                       [design choice]
T_cool = 298          # cooling-water supply temperature, K

m_st = 200            # kg of water in the storage tank                          [design choice]
Cp_st = 4180          # J/(kg K)
T_amb = 298           # K, ambient temperature (tank and next batch's feeds start here)
eta_transfer = 0.85   # fraction of jacket heat that reaches the tank            [design choice]
eta_hx = 0.70         # how well the exchanger passes tank heat to the feeds     [design choice]

V_A, V_B = 0.05, 0.05     # 50 litres of each feed, m3
T_A = 315                 # design feed temperature, K (42 C)

# Reaction constants (taken from the library)
A, Ea, dH = rxn["A"], rxn["Ea"], rxn["dH"]
order_A, order_B, nu_B = rxn["order_A"], rxn["order_B"], rxn["nu_B"]
gas_yield = rxn["gas_yield"]

rho = 1000           # density of the (water-like) liquid, kg/m^3                 [8]
Cp = 4180            # heat capacity, J/(kg K)                                   [8]

# Antoine constants for water: log10(P in mmHg) = a - b / (c + T in C)            [6]
ant_low = (8.07131, 1730.63, 233.426)     # 1 to 100 C    (Perry's Handbook, Table 13-4)   [6]
ant_high = (8.14019, 1810.94, 244.485)    # 99 to 374 C                                    [6]

def P_vap(T):
    """Vapour pressure of water in Pa (Antoine). T in K, one number or an array."""
    T_C = T - 273.15
    a, b, c = ant_low
    log_low = a - b / (c + T_C)
    a, b, c = ant_high
    log_high = a - b / (c + T_C)
    return 10 ** np.where(T_C <= 100, log_low, log_high) * 133.322    # pick the right set, mmHg -> Pa

V = V_A + V_B                              # total liquid volume
C_A0 = rxn["conc_A"] * V_A / V             # starting concentration of A after mixing
C_B0 = rxn["conc_B"] * V_B / V             # starting concentration of B after mixing

k = A * np.exp(-Ea / (R * T_A))            # Arrhenius equation                  [7]
r = k * C_A0**order_A * C_B0**order_B      # starting reaction rate, mol/(m3 s)
heat_generated = (-dH) * r * V             # W released at t = 0
dT_ad = (-dH) * C_A0 / (rho * Cp)          # K: temperature rise if ALL of A reacts with no cooling   [7]

print("\n" + "=" * 72)
print(f"  1. INITIAL CONDITIONS (t = 0, no cooling): {chosen}")
print("=" * 72)
print(f"  Reaction: {rxn['equation']}")
print(f"  Starting concentration C_A0            {C_A0:>14,.0f} mol/m³")
print(f"  Feed temperature                       {T_A:>14.1f} K")
print(f"  Rate constant k                        {k:>14.3e} s^-1")
print(f"  Initial heat generation                {heat_generated/1000:>14,.1f} kW")
print(f"  Maximum jacket cooling                 {Q_max/1000:>14,.1f} kW")
print(f"  Initial heating rate (no cooling)      {heat_generated/(rho*Cp*V)*60:>14.1f} K/min")
print(f"  Adiabatic temperature rise             {dT_ad:>14.1f} K")
