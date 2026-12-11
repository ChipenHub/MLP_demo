from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .training import infer


def classifier_evaluation(data, split, runs, names, selected):
    train, _, test = split.ids
    y = data.values[:, -1].astype(int)
    majority = int(np.bincount(y[train.numpy()]).argmax())
    truth = y[test.numpy()]
    samples = data.values[test.numpy(), :-1]
    outputs = {key: infer(record, samples).argmax(axis=1) for key, record in runs.items()}
    outputs["majority"] = np.full(len(test), majority)
    labels = {**names, "majority":"Training majority"}
    scores = [[labels[k], float(accuracy_score(truth, pred)), float(f1_score(truth,pred,average="macro")),
               runs[k]["seconds"] if k in runs else 0] for k,pred in outputs.items()]
    chosen = selected if selected in outputs else next(iter(runs))
    pairs = Counter(zip(truth.tolist(),outputs[chosen].tolist()))
    return dict(task="classification",scores=scores,model=chosen,models=list(labels.items()),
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
