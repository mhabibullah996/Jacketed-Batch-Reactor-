"""
Section 8 - Ask the model: will it breach?
Owner: Sayed Abbas

The user types a feed temperature and controller gain; the trained k-NN model answers SAFE or BREACH.

References used here (full list in README.md):
  [11] scikit-learn

Run the whole project from the repository folder with:   python src/main.py
Running this file on its own also works: it first runs every earlier section it imports.
"""

from s7_economics import *      # everything from the earlier sections (variables, functions, results)

def is_number(text):
    """True if text is a positive number such as 315 or 0.5"""
    return text.replace(".", "", 1).isdigit()

print("\n  8. WILL THE REACTOR BREACH? Type a feed temperature and Kp (press Enter to stop).")
print("  The model was trained on T_feed 295-335 K and Kp 0-2 W/Pa.")
while True:
    T_text = input("\n  Feed temperature in K: ").strip()
    if T_text == "":
        break                                         # empty input -> stop
    Kp_text = input("  Controller gain Kp in W/Pa: ").strip()
    if not (is_number(T_text) and is_number(Kp_text)):
        print("  Please type numbers only, e.g. 315 and 0.5")
        continue                                      # ask again
    T_user, Kp_user = float(T_text), float(Kp_text)
    if not (295 <= T_user <= 335 and Kp_user <= 2):
        print("  Warning: outside the training range, the model is guessing here.")
    case = pd.DataFrame([[T_user, Kp_user]], columns=["T_feed", "Kp"])
    if knn.predict(scaler.transform(case))[0] == 1:  # same scaling as in training, then ask the 5 neighbours
        print("  Prediction: BREACH - the pressure would go above the limit")
    else:
        print("  Prediction: SAFE")
