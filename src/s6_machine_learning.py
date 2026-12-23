"""
Section 6 - Machine learning: k-NN breach classifier
Owner: Sayed Abbas

Simulates 500 random batches (saved to data/ml_dataset.csv), trains a k-NN classifier on 75 % of
them, tests it on the other 25 % and draws its decision boundary.

References used here (full list in README.md):
  [11] scikit-learn (Pedregosa et al., 2011); CHE-226 lecture T15

Run the whole project from the repository folder with:   python src/main.py
Running this file on its own also works: it first runs every earlier section it imports.
"""

from s5_parameter_sweep import *      # everything from the earlier sections (variables, functions, results)

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

rng = np.random.default_rng(0)                    # fixed seed so everyone gets the same numbers
n_runs = 500
T_rand = rng.uniform(295, 335, n_runs)            # random feed temperatures
Kp_rand = rng.uniform(0, 2, n_runs)               # random gains
df_ml = pd.DataFrame([simulate(Kp, T) for Kp, T in zip(Kp_rand, T_rand)])
df_ml.to_csv("data/ml_dataset.csv", index=False)

print("\n" + "=" * 72)
print("  6. MACHINE LEARNING: k-NN BREACH CLASSIFIER")
print("=" * 72)
print(f"  {n_runs} random runs, {df_ml['breach'].sum()} breaches -> saved to data/ml_dataset.csv")

if df_ml["breach"].nunique() < 2:                 # ML needs both safe and breach examples
    raise ValueError("Every run gave the same result, so there is nothing to learn. "
                     "Change the T_feed / Kp ranges or the reaction.")

X = df_ml[["T_feed", "Kp"]]        # inputs
y = df_ml["breach"]                # answer to predict (0 or 1)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)    # 25 % kept for testing, same safe/breach mix in both

# k-NN (lecture T15): a new setting gets the majority answer of its 5 closest training runs.
# It has no equation: the trained "model" is the training runs themselves.
# T_feed is ~300 and Kp ~1, so both are scaled to mean 0, std 1 first, or T_feed would decide the distance alone.
scaler = StandardScaler().fit(X_train)
knn = KNeighborsClassifier(n_neighbors=5).fit(scaler.transform(X_train), y_train)

pred = knn.predict(scaler.transform(X_test))
cm = confusion_matrix(y_test, pred)               # rows = actual (safe, breach), columns = predicted
print(f"\n  Test accuracy: {accuracy_score(y_test, pred):.1%}")
print(f"  {'':>16}{'Pred SAFE':>12}{'Pred BREACH':>13}")
print(f"  {'Actual SAFE':>16}{cm[0, 0]:>12}{cm[0, 1]:>13}")
print(f"  {'Actual BREACH':>16}{cm[1, 0]:>12}{cm[1, 1]:>13}   <- bottom-left = missed breaches")

# Decision boundary over the simulated points
Tg, Kg = np.meshgrid(np.linspace(295, 335, 200), np.linspace(0, 2, 200))
grid = pd.DataFrame({"T_feed": Tg.ravel(), "Kp": Kg.ravel()})
Z = knn.predict(scaler.transform(grid)).reshape(Tg.shape)
fig, ax = plt.subplots(figsize=(8, 5))
ax.contourf(Tg, Kg, Z, levels=[-0.5, 0.5, 1.5], colors=['#c8e6c9', '#ffcdd2'])
ax.scatter(df_ml.T_feed, df_ml.Kp, c=df_ml.breach.map({0: '#2e7d32', 1: '#c62828'}), s=12)
ax.set_xlabel("Feed temperature (K)")
ax.set_ylabel("Controller gain Kp (W/Pa)")
ax.set_title(f"k-NN decision boundary (dots = simulated runs, red = breach), accuracy {accuracy_score(y_test, pred):.1%}")
fig.tight_layout()
plt.show()
