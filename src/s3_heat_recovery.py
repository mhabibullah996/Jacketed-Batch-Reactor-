"""
Section 3 - Heat recovery and feed preheating
Owner: Ifra Asim

Stores the heat removed by the jacket in a hot-water tank and works out how far it can preheat the
next batch's feeds.

References used here (full list in README.md):
  [8] Felder & Rousseau (sensible-heat energy balance)

Run the whole project from the repository folder with:   python src/main.py
Running this file on its own also works: it first runs every earlier section it imports.
"""

from s2_reactor_model import *      # everything from the earlier sections (variables, functions, results)

Kp = 1.0                                                    # the controller setting that worked
t, C_A, T, P, Q = run_batch(Kp, T_A)

heat_absorbed = np.trapezoid(Q, t)                          # J removed by the jacket
heat_so_far = cumulative_trapezoid(Q, t, initial=0)         # J removed up to each moment
T_st = T_amb + eta_transfer * heat_so_far / (m_st * Cp_st)  # storage-tank temperature at each moment

Q_available = m_st * Cp_st * (T_st[-1] - T_amb)             # heat stored in the tank
feed_heat_capacity = rho * Cp * V                           # J/K for both feeds together
heat_needed = feed_heat_capacity * (T_A - T_amb)            # heat to take feeds from 298 K to 315 K
T_feed_max = T_amb + eta_hx * Q_available / feed_heat_capacity    # hottest the exchanger can make them
T_feed_new = min(T_A, T_feed_max, T_st[-1] - 1)             # stop at the target, or earlier if limited
energy_to_feeds = feed_heat_capacity * (T_feed_new - T_amb) # heat actually delivered
heat_drawn = energy_to_feeds / eta_hx                       # tank gives up more (exchanger loses 30%)

print("\n" + "=" * 72)
print(f"  3. HEAT RECOVERY & FEED PREHEATING (Kp = {Kp})")
print("=" * 72)
print(f"  Heat absorbed by jacket                {heat_absorbed/1e6:>14.1f} MJ")
print(f"  Storage tank final temperature         {T_st[-1]-273.15:>14.1f} °C")
print(f"  Heat needed to bring feeds to {T_A} K   {heat_needed/1e6:>14.2f} MJ")
print(f"  Heat delivered to feeds                {energy_to_feeds/1e6:>14.2f} MJ")
print(f"  Preheated feed temperature             {T_feed_new-273.15:>14.1f} °C")
print(f"  Heat left in tank                      {(Q_available-heat_drawn)/1e6:>14.2f} MJ")
print(f"  Energy saved vs heating from scratch   {energy_to_feeds/heat_needed:>14.0%}")

plt.figure()
plt.plot(t/60, T - 273.15, label="Reactor")
plt.plot(t/60, T_st - 273.15, label="Storage tank")
plt.xlim(0, 60)
plt.xlabel("Time (min)")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.show()
