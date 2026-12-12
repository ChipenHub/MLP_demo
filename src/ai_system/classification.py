from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from .training import infer


def confidence_bins(confidence, correct):
    bins = np.minimum((confidence * 10).astype(int), 9)
    result = []
    for number in range(10):
        included = bins == number
        if included.any():
            result.append([number / 10, (number + 1) / 10, int(included.sum()),
                           float(confidence[included].mean()), float(correct[included].mean())])
    return result


def classifier_evaluation(data, split, runs, names, selected):
    train, _, test = split.ids
    y = data.values[:, -1].astype(int)
    majority = int(np.bincount(y[train.numpy()]).argmax())
    truth = y[test.numpy()]
    samples = data.values[test.numpy(), :-1]
    chosen = selected if selected in runs or selected == "majority" else next(iter(runs))
    outputs = {}
    confidence = np.ones(len(test))
    for key, record in runs.items():
        probabilities = infer(record, samples)
        outputs[key] = probabilities.argmax(axis=1)
        if key == chosen:
            confidence = probabilities.max(axis=1)
    outputs["majority"] = np.full(len(test), majority)
    labels = {**names, "majority":"Training majority"}
    scores = [[labels[k], float(accuracy_score(truth, pred)), float(f1_score(truth,pred,average="macro")),
               runs[k]["seconds"] if k in runs else 0] for k,pred in outputs.items()]
    calibration = confidence_bins(confidence, outputs[chosen] == truth)
    pairs = Counter(zip(truth.tolist(), outputs[chosen].tolist()))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, outputs[chosen], labels=range(len(data.classes)), zero_division=0)
    by_class = [[name, float(precision[i]), float(recall[i]), float(f1[i]), int(support[i])]
                for i, name in enumerate(data.classes)]
    return dict(task="classification",scores=scores,model=chosen,models=list(labels.items()),
                by_class=by_class, calibration=calibration,
                classes=data.classes, counts=np.bincount(truth).tolist(),
                matrix=[[int(a),int(b),n] for (a,b),n in sorted(pairs.items())],
                features=data.features,target=data.target,defaults=np.median(data.values[train.numpy(),:-1],axis=0).tolist())


def classifier_predictions(data, split, runs, names, values):
    predictions = []
    for key,record in runs.items():
        probabilities = infer(record,[values])[0]
        predictions.append([names[key],data.classes[int(probabilities.argmax())],*probabilities.tolist()])
    majority = int(np.bincount(data.values[split.ids[0].numpy(),-1].astype(int)).argmax())
    predictions.append(["Training majority",data.classes[majority],*[float(i==majority) for i in range(len(data.classes))]])
    return dict(predictions=predictions)
