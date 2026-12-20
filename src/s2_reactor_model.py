"""
Section 2 - Reactor model and pressure controller
Owner: Muhammad Habibullah

Defines cooling() (proportional pressure controller with jacket limits), run_batch() (solves the
mole and energy balances with solve_ivp) and simulate() (one batch as one table row), then compares
four controller gains at the design feed temperature.

References used here (full list in README.md):
  [7] Fogler (mole and energy balances)  [8] Felder & Rousseau (ideal gas, Dalton's law)
  [9] Seborg et al. (proportional control)  [10] SciPy / Radau method

Run the whole project from the repository folder with:   python src/main.py
Running this file on its own also works: it first runs every earlier section it imports.
"""

from s1_reaction_library import *      # everything from the earlier sections (variables, functions, results)

# Proportional controller with output limits [9]
def cooling(Kp, P, T):
    """Cooling (W) asked for by the controller, Kp*(P - P_set), limited by the jacket:
    never below 0, never above Q_max, never above UA*(T - T_cool)."""
    jacket_limit = np.minimum(Q_max, UA * np.maximum(T - T_cool, 0))
    return np.clip(Kp * (P - P_set), 0, jacket_limit)   # 0 when Pressure is below P_set and not more than the jacket limit

def run_batch(Kp, T_feed):
    """Simulate one 2-hour batch. Returns time (s), C_A, T, P and Q at every second."""
    n_air = (P0 - P_vap(T_feed)) * V_head / (R * T_feed)    # air in the headspace at t=0 (1 atm = air + water vapour)

    def pressure(C_A, T):
        n_gas = n_air + gas_yield * (C_A0 - C_A) * V         # air + gas made by the reaction
        return n_gas * R * T / V_head + P_vap(T)            # ideal gas + water vapour (Dalton's law)   [8]

    def rates(t, y):                                        # how fast each state is changing right now
        C_A, C_B, T = max(y[0], 0), max(y[1], 0), y[2]      # a concentration can't go negative
        r = A * np.exp(-Ea / (R * T)) * C_A**order_A * C_B**order_B
        Q = cooling(Kp, pressure(C_A, T), T)
        return [-r, -nu_B * r, ((-dH) * r * V - Q) / (rho * Cp * V)]     # dC_A/dt, dC_B/dt, dT/dt   mole + energy balances [7]

    sol = solve_ivp(rates, [0, 7200], [C_A0, C_B0, T_feed], method='Radau',     # implicit Radau method for stiff ODEs [10]
                    t_eval=np.linspace(0, 7200, 7201))      # one saved point every second
    if not sol.success:                                     # stop with a clear message if the solver fails
        raise RuntimeError("ODE solver failed: " + sol.message)
    C_A, T = sol.y[0], sol.y[2]
    P = pressure(C_A, T)
    return sol.t, C_A, T, P, cooling(Kp, P, T)

def simulate(Kp, T_feed):
    """One batch summarised as one table row."""
    t, C_A, T, P, Q = run_batch(Kp, T_feed)
    return dict(T_feed=T_feed, Kp=Kp,
                breach=int(P.max() > P_max),               # 1 = breach, 0 = safe
                peak_P_kPa=P.max() / 1000,
                peak_T_C=T.max() - 273.15,
                conversion=1 - C_A[-1] / C_A0,
                heat_MJ=np.trapezoid(Q, t) / 1e6)          # area under Q(t) = total heat removed

print("\n" + "=" * 72)
print(f"  2. CONTROLLER GAIN COMPARISON (T_feed = {T_A} K)")
print("=" * 72)
print(f"  {'Kp (W/Pa)':>9} | {'Peak P (kPa)':>12} | {'Peak T (°C)':>11} | {'Jacket heat (MJ)':>16} | Status")
print("  " + "-" * 70)
for Kp in [0, 0.2, 1.0, 2.0]:                              # bigger Kp = harder cooling for the same pressure
    t, C_A, T, P, Q = run_batch(Kp, T_A)
    if P.max() > P_max:
        status = f"BREACH at {t[np.argmax(P > P_max)]/60:.2f} min"    # first moment above the limit
    else:
        status = "SAFE"
    print(f"  {Kp:>9.1f} | {P.max()/1000:>12.1f} | {T.max()-273.15:>11.1f} | "
          f"{np.trapezoid(Q, t)/1e6:>16.1f} | {status}")
    plt.plot(t / 60, P / 1000, label=f"Kp={Kp}")

plt.axhline(P_max / 1000, color='r', ls='--', label="limit")
plt.xlim(0, 15)
plt.xlabel("Time (min)")
plt.ylabel("Pressure (kPa)")
plt.title(chosen)
plt.legend()
plt.show()
