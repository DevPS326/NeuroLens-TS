import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

np.random.seed(42)


def generate_synthetic_data(n_samples=1000):
    time = np.arange(n_samples)


    fatigue_trend = (
        0.5 * np.sin(time / 100) +     
        0.3 * np.linspace(0, 1, n_samples) + 
        np.random.normal(0, 0.1, n_samples)  
    )

    blink_rate = np.random.normal(15 + 10 * fatigue_trend, 2)
    fixation_duration = np.random.normal(200 + 150 * fatigue_trend, 20)
    pupil_dilation = np.random.normal(5 - 2 * fatigue_trend, 0.3)

    df = pd.DataFrame({
        "time": time,
        "blink_rate": blink_rate,
        "fixation_duration": fixation_duration,
        "pupil_dilation": pupil_dilation,
        "latent_fatigue": fatigue_trend 
    })

    return df


def extract_features(df, window=20):
    feature_df = df.copy()

  
    for col in ["blink_rate", "fixation_duration", "pupil_dilation"]:
        feature_df[f"{col}_mean"] = df[col].rolling(window).mean()
        feature_df[f"{col}_std"] = df[col].rolling(window).std()

  
    for col in ["blink_rate", "fixation_duration", "pupil_dilation"]:
        feature_df[f"{col}_lag1"] = df[col].shift(1)
        feature_df[f"{col}_lag2"] = df[col].shift(2)

    feature_df = feature_df.dropna().reset_index(drop=True)

    return feature_df



def create_labels(df):
    latent = df["latent_fatigue"]

    noise = np.random.normal(0, 0.2, len(df))
    latent = latent + noise

    threshold = np.percentile(latent, 60)
    labels = (latent > threshold).astype(int)

    return labels



def train_model(X, y):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    split = int(0.8 * len(X_scaled))
    X_train, X_test = X_scaled[:split], X_scaled[split:]
    y_train, y_test = y[:split], y[split:]

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        random_state=42
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    print("\n=== MODEL PERFORMANCE ===")
    print(classification_report(y_test, preds))

    return model, scaler

def compute_fatigue_score(model, scaler, X):
    X_scaled = scaler.transform(X)
    return model.predict_proba(X_scaled)[:, 1]

def detect_anomalies(X):
    iso = IsolationForest(contamination=0.05, random_state=42)
    preds = iso.fit_predict(X)
    return (preds == -1).astype(int)


def show_feature_importance(model, feature_names):
    importances = model.feature_importances_

    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)

    print("\n=== FEATURE IMPORTANCE ===")
    print(df.head())


def classify_zone(score):
    if score < 0.3:
        return "Alert"
    elif score < 0.7:
        return "Moderate"
    else:
        return "Fatigued"



def main():
    df = generate_synthetic_data()

    feature_df = extract_features(df)

    y = create_labels(feature_df)


    X = feature_df.drop(columns=["time", "latent_fatigue"])

    model, scaler = train_model(X, y)

    scores = compute_fatigue_score(model, scaler, X)
    feature_df["fatigue_score"] = scores


    feature_df["fatigue_score_smooth"] = (
        feature_df["fatigue_score"]
        .rolling(30, min_periods=1)
        .mean()
    )

    baseline = feature_df.iloc[:100]["fatigue_score_smooth"].mean()
    feature_df["fatigue_drift"] = feature_df["fatigue_score_smooth"] - baseline


    feature_df["anomaly"] = detect_anomalies(X)


    feature_df["fatigue_zone"] = feature_df["fatigue_score_smooth"].apply(classify_zone)

    show_feature_importance(model, X.columns)

    print("\n=== ZONE DISTRIBUTION ===")
    print(feature_df["fatigue_zone"].value_counts())

    print("\n=== SAMPLE OUTPUT ===")
    print(feature_df.head())

    return feature_df


if __name__ == "__main__":
    final_df = main()

    plt.figure(figsize=(10, 5))

    plt.plot(final_df["fatigue_score"], alpha=0.3, label="Raw")
    plt.plot(final_df["fatigue_score_smooth"], linewidth=2, label="Smoothed")

    anomalies = final_df[final_df["anomaly"] == 1]
    plt.scatter(anomalies.index, anomalies["fatigue_score"], color="red", label="Anomalies")

    plt.title("Fatigue Analysis")
    plt.legend()
    plt.show()