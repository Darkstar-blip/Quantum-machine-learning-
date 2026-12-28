import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class BenchmarkConfig:
    # Reproducibility & CV
    random_seed: int = int(os.getenv("QML_RANDOM_SEED", "42"))
    n_splits: int = int(os.getenv("QML_CV_SPLITS", "5"))
    test_size: float = float(os.getenv("QML_TEST_SIZE", "0.2"))
    shuffle: bool = os.getenv("QML_SHUFFLE", "true").lower() == "true"

    # Quantum Feature Map / QSVC
    n_qubits: int = int(os.getenv("QML_N_QUBITS", "4"))
    feature_map_reps: int = int(os.getenv("QML_FEATURE_MAP_REPS", "2"))
    entanglement: str = os.getenv("QML_ENTANGLEMENT", "linear")
    shots: int = int(os.getenv("QML_SHOTS", "1024"))
    qsvc_c: float = float(os.getenv("QML_QSVC_C", "1.0"))

    # Projected Quantum Kernel
    proj_gamma: float = float(os.getenv("QML_PROJ_GAMMA", "1.0"))
    proj_c: float = float(os.getenv("QML_PROJ_C", "1.0"))
    proj_observable: str = os.getenv("QML_PROJ_OBSERVABLE", "Z")

    # PennyLane QNN
    qnn_layers: int = int(os.getenv("QML_QNN_LAYERS", "2"))
    qnn_epochs: int = int(os.getenv("QML_QNN_EPOCHS", "50"))
    qnn_learning_rate: float = float(os.getenv("QML_QNN_LR", "0.05"))
    qnn_batch_size: int = int(os.getenv("QML_QNN_BATCH_SIZE", "16"))

    # Artifact paths
    results_dir: str = os.getenv("QML_RESULTS_DIR", str(BASE_DIR / "results"))
    qsvc_results_dir: str = os.getenv("QML_QSVC_RESULTS_DIR", str(BASE_DIR / "results" / "qsvc_cv"))
    proj_results_dir: str = os.getenv("QML_PROJ_RESULTS_DIR", str(BASE_DIR / "results" / "projected_kernel_cv"))
    baseline_results_dir: str = os.getenv("QML_BASELINE_RESULTS_DIR", str(BASE_DIR / "results" / "baselines"))
