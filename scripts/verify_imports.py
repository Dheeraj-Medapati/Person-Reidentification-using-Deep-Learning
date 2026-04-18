import sys
import os

sys.path.insert(0, os.path.abspath('.'))

errors = []

try:
    from backend.app.config import EMBEDDING_DIM, CROPS_DIR, UPLOAD_DIR
    assert EMBEDDING_DIM == 512, f"EMBEDDING_DIM should be 512, got {EMBEDDING_DIM}"
    print(f"[OK] config.py — EMBEDDING_DIM = {EMBEDDING_DIM}")
except Exception as e:
    errors.append(f"config.py: {e}")

try:
    from ml.models.embeddings.extractor import BaseExtractor, get_default_extractor
    print("[OK] ml.models.embeddings.extractor")
except Exception as e:
    errors.append(f"extractor.py: {e}")

try:
    from ml.models.embeddings.similarity import (
        cosine_similarity, cosine_distance, l2_distance,
        batch_cosine_similarity, top_k_indices, is_match
    )
    import numpy as np
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    assert abs(cosine_similarity(a, b) - 1.0) < 1e-5
    print("[OK] ml.models.embeddings.similarity")
except Exception as e:
    errors.append(f"similarity.py: {e}")

try:
    from ml.training.callbacks import EarlyStopping, LossLogger, ModelCheckpoint
    es = EarlyStopping(patience=2)
    assert not es(1.0)   # first call sets best=1.0
    assert not es(0.5)   # improvement, wait reset
    assert not es(0.4)   # improvement, wait reset
    assert not es(0.4)   # no improvement, wait=1, patience=2 → not yet
    assert es(0.4)       # no improvement, wait=2, patience=2 → stop
    print("[OK] ml.training.callbacks")
except Exception as e:
    errors.append(f"callbacks.py: {e}")

try:
    from ml.training.experiment_tracker import ExperimentTracker
    print("[OK] ml.training.experiment_tracker")
except Exception as e:
    errors.append(f"experiment_tracker.py: {e}")

try:
    from ml.training.evaluate import evaluate_reid
    import numpy as np
    # Minimal sanity check: 2 queries, 4 gallery items, 2 identities
    qf = np.random.randn(2, 512).astype(np.float32)
    gf = np.random.randn(4, 512).astype(np.float32)
    ql = np.array([0, 1])
    gl = np.array([0, 0, 1, 1])
    metrics = evaluate_reid(qf, ql, gf, gl)
    assert 'rank1' in metrics and 'mAP' in metrics
    print(f"[OK] ml.training.evaluate — metrics: {metrics}")
except Exception as e:
    errors.append(f"evaluate.py: {e}")

try:
    from ml.inference.batch_processor import BatchProcessor
    print("[OK] ml.inference.batch_processor")
except Exception as e:
    errors.append(f"batch_processor.py: {e}")

try:
    from ml.training.train_detector import train_yolo
    print("[OK] ml.training.train_detector")
except Exception as e:
    errors.append(f"train_detector.py: {e}")

if errors:
    print("\n[FAIL] The following errors occurred:")
    for err in errors:
        print(f"  ❌ {err}")
    sys.exit(1)
else:
    print("\n✅ All checks passed!")
