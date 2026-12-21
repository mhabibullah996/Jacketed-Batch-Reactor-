"""
Section 4 - Validation
Owner: Aman Gul

Compares the model with answers known to be true: the adiabatic hand calculation, the exact
first-order solution, an independent literature rate constant and the boiling point of water.

References used here (full list in README.md):
  [3] Eldridge & Piret (1950) (independent k)  [6] Antoine constants  [7] Fogler (exact solution)

Run the whole project from the repository folder with:   python src/main.py
Running this file on its own also works: it first runs every earlier section it imports.
"""

from s3_heat_recovery import *      # everything from the earlier sections (variables, functions, results)

# Check 1: with no cooling (Kp = 0) the final temperature must equal the hand calculation T0 + dT_ad
T_final_sim = run_batch(0, T_A)[2][-1]          # [2] = the T array, [-1] = its last value
T_final_hand = T_A + dT_ad

# Check 2: at constant T a first-order reaction must follow the exact formula C_A = C_A0 e^(-kt)   [7]
t_check = np.linspace(0, 600, 601)
sol_iso = solve_ivp(lambda t, y: [-k * y[0]], [0, 600], [C_A0], method='Radau', t_eval=t_check)
gap_iso = np.max(np.abs(sol_iso.y[0] - C_A0 * np.exp(-k * t_check))) / C_A0 * 100

# Check 3: our rate constant at 25 C against an independent literature value   [3]
k_25 = A * np.exp(-Ea / (R * 298.15))

# Check 4: the Antoine equation must give 1 atm at 100 C (water boils)
P_100 = P_vap(373.15)

print("\n" + "=" * 72)
print("  4. VALIDATION")
print("=" * 72)
print(f"  {'Check':<38} | {'Expected':>11} | {'Code':>11} | {'Error':>7}")
print("  " + "-" * 70)
print(f"  {'Adiabatic final T (K)':<38} | {T_final_hand:>11.2f} | {T_final_sim:>11.2f} | "
      f"{abs(T_final_sim - T_final_hand) / T_final_hand * 100:>6.2f}%")
if order_A == 1 and order_B == 0:               # the exact formula only holds for a first-order reaction
    print(f"  {'Isothermal C_A vs exact (max gap)':<38} | {'0':>11} | {gap_iso:>10.3f}% | {gap_iso:>6.2f}%")
print(f"  {'k at 25 C vs literature':<38} | {rxn['k_lit']:>11.3e} | {k_25:>11.3e} | "
      f"{abs(k_25 - rxn['k_lit']) / rxn['k_lit'] * 100:>6.1f}%")
print(f"  {'Water vapour pressure at 100 C (kPa)':<38} | {101.325:>11.2f} | {P_100/1000:>11.2f} | "
      f"{abs(P_100 - P0) / P0 * 100:>6.2f}%")
print(f"\n  Sources: {rxn['source']}")
