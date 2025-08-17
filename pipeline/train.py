import joblib, pathlib, json, os
import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from pipeline.data import load_data

ART_DIR = pathlib.Path("models"); ART_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = ART_DIR / "model.joblib"
METRICS_PATH = ART_DIR / "metrics.json"
EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "iris-demo")
MIN_F1_TO_PROMOTE = float(os.getenv("MIN_F1_TO_PROMOTE", "0.92"))

def train():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run() as run:
        X_train, X_test, y_train, y_test = load_data()

        params = {"n_estimators": 150, "random_state": 42}
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(**params))
        ])
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_macro": float(f1_score(y_test, y_pred, average="macro"))
        }

        # log params/metrics/artifacts
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        joblib.dump(clf, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2))
        mlflow.log_artifact(str(MODEL_PATH), artifact_path="model")
        mlflow.log_artifact(str(METRICS_PATH), artifact_path="metrics")

        # lightweight promotion decision (gate)
        ok = metrics["f1_macro"] >= MIN_F1_TO_PROMOTE
        # emit “gate” as run tag the CI can read
        mlflow.set_tag("promote_ok", str(ok).lower())
        print("metrics:", metrics, "promote_ok:", ok)

    return metrics

if __name__ == "__main__":
    train()
