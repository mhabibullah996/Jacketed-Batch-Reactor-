"""
Section 5 - Parameter sweep and safety map
Owner: Fouad Idrees

Runs 99 batches (9 feed temperatures x 11 controller gains), saves them to data/sweep_results.csv
and draws the safe/breach map.

References used here (full list in README.md):
  (no external constants: uses the model from Sections 1-2)

Run the whole project from the repository folder with:   python src/main.py
Running this file on its own also works: it first runs every earlier section it imports.
"""

from s4_validation import *
import os      # everything from the earlier sections (variables, functions, results)

T_list = np.linspace(295, 335, 9)              # feed temperatures: 295, 300, ... 335 K
Kp_list = np.round(np.linspace(0, 2, 11), 2)   # gains: 0, 0.2, ... 2.0

df = pd.DataFrame([simulate(Kp, T_feed) for T_feed in T_list for Kp in Kp_list])   # 99 batches, one row each
os.makedirs("data", exist_ok=True)              # outputs go in the data/ folder
df.to_csv("data/sweep_results.csv", index=False)

print("\n" + "=" * 72)
print("  5. PARAMETER SWEEP (grid of T_feed × Kp)")
print("=" * 72)
print(f"  Total runs {len(df)}, breach runs {df['breach'].sum()}  -> saved to data/sweep_results.csv")

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

pivot = df.pivot(index='Kp', columns='T_feed', values='breach')   # rows = Kp, columns = T_feed, 0/1 in each cell
fig, ax = plt.subplots(figsize=(8, 5))
ax.imshow(pivot.values, origin='lower', aspect='auto',
          cmap=ListedColormap(['#4caf50', '#e53935']), vmin=0, vmax=1,      # green = 0 (safe), red = 1 (breach)
          extent=[292.5, 337.5, -0.1, 2.1])                                # half a cell of padding on each side
ax.set_xticks(T_list)
ax.set_yticks(Kp_list)
ax.axvline(T_A, color='black', ls='--', lw=1.5)                            # design feed temperature
ax.set_xlabel("Feed temperature (K)")
ax.set_ylabel("Controller gain Kp (W/Pa)")
ax.set_title("Which settings keep the reactor safe?")
ax.legend(handles=[Patch(color='#4caf50', label='Safe'), Patch(color='#e53935', label='Breach')],
          loc='upper left', bbox_to_anchor=(1.01, 1))
fig.tight_layout()
plt.show()
