"""
Section 7 - Economics
Owner: Muhammad Habibullah

Works out the yearly saving and simple payback time of the heat-recovery system.

References used here (full list in README.md):
  [12] NEPRA tariff decision (2026)  [13] group cost estimate, SBP exchange rate

Run the whole project from the repository folder with:   python src/main.py
Running this file on its own also works: it first runs every earlier section it imports.
"""

from s6_machine_learning import *      # everything from the earlier sections (variables, functions, results)

price_heat = 33.38         # PKR per kWh, NEPRA national average tariff for 2026  [12]
batches_per_year = 1500    # about 5 batches a day, 300 days a year             [design choice]
capital_recovery = 1660000 # PKR (tank + piping, installed): estimated [13]

saving_per_year = energy_to_feeds / 3.6e6 * price_heat * batches_per_year   # J -> kWh -> PKR -> per year

print("\n" + "=" * 72)
print(f"  7. ECONOMICS (Kp = 1.0, T_feed = {T_A} K)")
print("=" * 72)
print(f"  Saving per year from heat recovery     {saving_per_year:>14,.0f} PKR")
print(f"  Cost of the recovery equipment         {capital_recovery:>14,.0f} PKR")
print(f"  Simple payback time                    {capital_recovery / saving_per_year:>14.1f} years")
