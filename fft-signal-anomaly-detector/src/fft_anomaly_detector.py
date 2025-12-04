import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import rfft
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import os

# -----------------------------------------------------
# 1. SIGNAL GENERATION
# -----------------------------------------------------

def generate_signal(fs=500, duration=1.0, base_freq=10, noise_level=0.2, anomaly=False):
    n_samples = int(fs * duration)
    t = np.linspace(0, duration, n_samples, endpoint=False)

    signal = np.sin(2 * np.pi * base_freq * t)

    if anomaly:
        signal += 0.5 * np.sin(2 * np.pi * 50 * t)  
        signal += noise_level * np.random.randn(n_samples)
    else:
        signal += (noise_level / 2) * np.random.randn(n_samples)

    return t, signal


def build_dataset(n_normal=300, n_anomalous=300):
    signals = []
    labels = []

    for _ in range(n_normal):
        _, s = generate_signal(anomaly=False)
        signals.append(s)
        labels.append(0)

    for _ in range(n_anomalous):
        _, s = generate_signal(anomaly=True)
        signals.append(s)
        labels.append(1)

    return np.array(signals), np.array(labels)


# -----------------------------------------------------
# 2. FFT FEATURE EXTRACTION
# -----------------------------------------------------

def extract_fft_features(signal, n_top=60):
    spectrum = np.abs(rfft(signal))
    return spectrum[:n_top]


# -----------------------------------------------------
# 3. PLOT EXAMPLES
# -----------------------------------------------------

def plot_examples():
    base_dir = os.path.dirname(os.path.abspath(__file__))  # folder of this script
    figures_dir = os.path.join(base_dir, "..", "figures")
    os.makedirs(figures_dir, exist_ok=True)

    t, normal = generate_signal(anomaly=False)
    _, abnormal = generate_signal(anomaly=True)

    # Time-domain plot
    plt.figure()
    plt.plot(t, normal, label="Normal")
    plt.plot(t, abnormal, label="Anomalous", alpha=0.7)
    plt.legend()
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.title("Time-domain Signals")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "time_domain_signals.png"), dpi=300)
    plt.close()

    # FFT plot
    normal_fft = extract_fft_features(normal, n_top=100)
    abnormal_fft = extract_fft_features(abnormal, n_top=100)

    freqs = np.arange(len(normal_fft))

    plt.figure()
    plt.plot(freqs, normal_fft, label="Normal FFT")
    plt.plot(freqs, abnormal_fft, label="Anomalous FFT", alpha=0.7)
    plt.legend()
    plt.xlabel("Frequency Bin")
    plt.ylabel("Magnitude")
    plt.title("Frequency-domain (FFT) Comparison")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "fft_comparison.png"), dpi=300)
    plt.close()

# -----------------------------------------------------
# 4. TRAIN + EVALUATE MODEL
# -----------------------------------------------------

def train_model():
    signals, labels = build_dataset()

    X = np.array([extract_fft_features(s) for s in signals])
    y = labels

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    print("CLASSIFICATION REPORT:")
    print(classification_report(y_test, y_pred))
    print("\nCONFUSION MATRIX:")
    print(confusion_matrix(y_test, y_pred))

    return clf


# -----------------------------------------------------
# 5. RUN EVERYTHING
# -----------------------------------------------------

if __name__ == "__main__":
    print("Generating plots...")
    plot_examples()

    print("Training classifier...")
    model = train_model()

    print("\nDone! Check 'figures/' folder for images.")
