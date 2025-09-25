import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
import matplotlib.pyplot as plt

# ---- Load your file ----
df_raw = pd.read_csv("team_stats_2003_2023.csv")

# ---- Build a clean feature set from columns that actually exist in the CSV ----
# Your CSV has season-level stats, not game-level results.
# We'll create a season "win" label = 1 if team win% > 0.5, else 0.
if "win_loss_perc" in df_raw.columns:
    win_label = (df_raw["win_loss_perc"] > 0.5).astype(int)
elif {"wins","losses"}.issubset(df_raw.columns):
    win_label = (df_raw["wins"] > df_raw["losses"]).astype(int)
else:
    raise KeyError("Need either 'win_loss_perc' or ('wins','losses') to build a win label.")

# Use the columns that exist in your file
needed = ["total_yards","pass_yds","rush_yds","turnovers","penalties_yds","turnover_pct"]
missing = [c for c in needed if c not in df_raw.columns]
# If any are missing, drop them from the feature list
features = [c for c in needed if c in df_raw.columns]
if len(features) == 0:
    raise KeyError("No usable features found. Check the CSV column names.")

df = pd.DataFrame({f: df_raw[f] for f in features})
df["win"] = win_label

# Drop rows with any NaNs in selected columns
df = df.dropna(subset=features + ["win"])

X = df[features]
Y = df["win"]

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, Y_train)

Y_pred = model.predict(X_test)
Y_proba = model.predict_proba(X_test)[:, 1]

print("Accuracy:", round(accuracy_score(Y_test, Y_pred), 4))
print("ROC-AUC:", round(roc_auc_score(Y_test, Y_proba), 4))

importances = model.feature_importances_
plt.barh(features, importances)
plt.xlabel("Importance")
plt.title("Feature Importance in NFL Season Outcome (Win > 50%)")
plt.tight_layout()
plt.show()
