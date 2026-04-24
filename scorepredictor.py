import numpy as np
from sklearn.linear_model import LogisticRegression

# ---------------- TRAINING DATA ----------------
# Features: [Home_Available, Team_Rating_Diff, Recent_Form]
X = np.array([
    [1, 20, 4],
    [0, -15, 1],
    [1, 10, 3],
    [0, -25, 0],
    [1, 30, 5],
    [0, -5, 2],
    [1, 15, 4],
    [0, -10, 1]
])

# Output: 1 = Win, 0 = Lose
y = np.array([1, 0, 1, 0, 1, 0, 1, 0])

# ---------------- MODEL ----------------
model = LogisticRegression()
model.fit(X, y)

# ---------------- USER INPUT ----------------
print("🏏 MATCH SCORE PREDICTOR 🏏")

home = int(input("Is it a home match? (1 = Yes, 0 = No): "))
rating_diff = int(input("Enter Team Rating Difference (+/- number): "))
form = int(input("Enter recent form (0 to 5 wins in last 5 matches): "))

# ---------------- PREDICTION ----------------
input_data = np.array([[home, rating_diff, form]])

prediction = model.predict(input_data)
probability = model.predict_proba(input_data)[0][1]  # chance of win

# ---------------- RESULT ----------------
print("\n📊 ANALYSIS RESULT 📊")

if prediction[0] == 1:
    print("🏆 Prediction: YOUR TEAM WILL WIN!")
else:
    print("❌ Prediction: YOUR TEAM MAY LOSE")

print(f"🔥 Winning Confidence: {round(probability * 100, 2)}%")

# ---------------- SIMPLE CONCLUSION ----------------
if probability > 0.7:
    print("💡 Strong chance of winning. Good team performance expected.")
elif probability > 0.4:
    print("⚖️ Tough match. Outcome is balanced.")
else:
    print("⚠️ Weak chance of winning. Needs improvement.")