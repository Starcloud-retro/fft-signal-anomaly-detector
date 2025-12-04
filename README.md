<h1 align="center">🎧 FFT-Based Signal Anomaly Detection System</h1>

<p align="center">
  <em>A defence-oriented ML project for detecting interference and anomalous communication signals using FFT & RandomForest.</em>
</p>

<hr>

<h2>🚀 Features</h2>
<ul>
  <li>600+ synthetic signals generated programmatically</li>
  <li>FFT-based spectral feature extraction</li>
  <li>RandomForest classifier trained on frequency-domain features</li>
  <li>100% accuracy on synthetic dataset</li>
  <li>Time-domain & frequency-domain visualizations</li>
  <li>Clean project architecture with reports, figures, and code</li>
</ul>

<hr>

<h2>📁 Project Structure</h2>

<pre>
fft-signal-anomaly-detector/
│
├── src/
│   └── fft_anomaly_detector.py
│
├── figures/
│   ├── time_domain_signals.png
│   └── fft_comparison.png
│
├── reports/
│   ├── FFT_Anomaly_Detector_Report.pdf
│   └── FFT_Anomaly_Detector_Abstract.pdf
│
├── requirements.txt
└── README.md
</pre>

<hr>

<h2>📊 Output Visualizations</h2>

<h3>Time-Domain Signals</h3>
<p align="center">
  <img src="fft-signal-anomaly-detector/figures/fft_comparison.png" width="700">
</p>


<h3>FFT Comparison</h3>
<p align="center">
  <img src="fft-signal-anomaly-detector/figures/time_domain_signals.png" width="700">
</p>


<hr>

<h2>🧠 ML Workflow</h2>
<ol>
  <li>Generate normal & anomalous synthetic communication signals</li>
  <li>Extract spectral magnitudes using FFT (first 60 bins)</li>
  <li>Train RandomForest classifier</li>
  <li>Evaluate performance (precision, recall, F1-score)</li>
  <li>Visualize signal & FFT characteristics</li>
</ol>

<hr>

<h2>🔧 Technologies Used</h2>
<ul>
  <li>Python 3.10+</li>
  <li>NumPy</li>
  <li>SciPy</li>
  <li>Scikit-Learn</li>
  <li>Matplotlib</li>
</ul>

<hr>

<h2>📌 Future Enhancements</h2>
<ul>
  <li>Use real RF datasets instead of synthetic data</li>
  <li>Integrate with SDR (Software Defined Radio)</li>
  <li>Spectrogram generation using STFT for deep learning models</li>
  <li>Deploy on embedded microcontrollers for on-device detection</li>
</ul>

<hr>

<h2>✨ Author</h2>

<p>
  <strong>Shaik Zaheer Abbas</strong><br>
  AI & Mathematical Sciences Student | Researcher<br>
  Geethanjali College of Engineering and Technology, Hyderabad<br>
</p>
