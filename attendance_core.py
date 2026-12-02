"""Educational attendance workflow using synthetic numeric features only."""
from datetime import date, datetime
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROSTER = {f'S{i:03d}': f'Demo Student {i}' for i in range(1, 7)}
SUBJECTS = ['Machine Learning', 'Python Programming', 'Operating Systems']
COLUMNS = ['Date', 'Subject', 'Student ID', 'Student', 'Time', 'Method']
IDS = list(ROSTER)


def train_models():
    """Train two classifiers on independent, randomly generated feature spaces."""
    rng = np.random.default_rng(42)
    result = {}
    for modality in ['Face demo', 'Voice demo']:
        centers = rng.normal(0, 4, (len(IDS), 12))
        X = np.vstack([c + rng.normal(0, .65, (70, 12)) for c in centers])
        y = np.repeat(IDS, 70)
        model = make_pipeline(StandardScaler(), SVC(kernel='rbf', probability=True, random_state=42))
        model.fit(X, y)
        result[modality] = (model, centers)
    return result


def verify(models, claimed, face_id, voice_id, threshold=.70, seed=10):
    """Evaluate synthetic samples from two independent classifiers."""
    rng = np.random.default_rng(seed)
    results = {}
    for modality, sample in [('Face demo', face_id), ('Voice demo', voice_id)]:
        model, centers = models[modality]
        x = centers[IDS.index(sample)] + rng.normal(0, .65, 12)
        p = model.predict_proba(x.reshape(1, -1))[0]
        idx = int(np.argmax(p))
        results[modality] = {'predicted': str(model.classes_[idx]), 'confidence': float(p[idx])}
    accepted = all(r['predicted'] == claimed and r['confidence'] >= threshold for r in results.values())
    return accepted, results


def mark(log, student_id, subject, day, method='Manual', when=None):
    if student_id not in ROSTER or subject not in SUBJECTS:
        raise ValueError('Unknown student or subject')
    key = (str(day), subject, student_id)
    if any((r['Date'], r['Subject'], r['Student ID']) == key for r in log):
        return False
    log.append(dict(zip(COLUMNS, [str(day), subject, student_id, ROSTER[student_id],
                                (when or datetime.now()).strftime('%H:%M:%S'), method])))
    return True


def demo_records():
    from datetime import timedelta
    rng = np.random.default_rng(7)
    rows = []
    for offset in range(7, 0, -1):
        day = date.today() - timedelta(days=offset)
        for subject in SUBJECTS:
            for sid in IDS:
                if rng.random() < .78:
                    mark(rows, sid, subject, day, 'Sample data')
    return rows


def frame(log):
    return pd.DataFrame(log, columns=COLUMNS)
