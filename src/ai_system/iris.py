"""Standalone demonstration on sklearn's bundled Iris dataset."""
from flask import Blueprint, abort, request
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def iris_demo():
    routes = Blueprint("iris", __name__, url_prefix="/api/iris")
    fitted = None
    dataset = load_iris()
    species = dataset.target_names.tolist()

    @routes.get("")
    def preview():
        indices = [int((dataset.target == i).nonzero()[0][0]) for i in range(len(species))]
        return dict(features=dataset.feature_names, species=species, count=len(dataset.data),
                    samples=[[*dataset.data[i].tolist(), species[dataset.target[i]]] for i in indices])

    @routes.post("/train")
    def train():
        nonlocal fitted
        x_train, x_test, y_train, y_test = train_test_split(
            dataset.data, dataset.target, test_size=0.2, stratify=dataset.target, random_state=42)
        model = make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(16,), activation="relu", solver="lbfgs", max_iter=500, random_state=42))
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        fitted = model
        return dict(accuracy=accuracy_score(y_test, predictions), macroF1=f1_score(y_test, predictions, average="macro"),
                    matrix=confusion_matrix(y_test, predictions, labels=[0, 1, 2]).tolist(),
                    trainRows=len(y_train), testRows=len(y_test))

    @routes.post("/predict")
    def predict():
        if fitted is None:
            abort(409, "Train the Iris demo first.")
        form = request.get_json()
        values = form.get("values") if isinstance(form, dict) else None
        if not isinstance(values, list) or len(values) != 4 or not all(
                type(v) in (int, float) and 0 < v <= 1e6 for v in values):
            raise ValueError("Enter four positive measurements in centimetres (maximum 1,000,000).")
        probabilities = fitted.predict_proba([values])[0]
        return dict(species=species[int(probabilities.argmax())], probabilities=probabilities.tolist())

    return routes
