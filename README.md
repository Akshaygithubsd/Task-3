# Anomaly Detection in Wellness Data - MIT-BIH Arrhythmia Database

This project implements an anomaly detection system for ECG (Electrocardiogram) signals from the MIT-BIH Arrhythmia Database. It identifies various types of anomalies including heart rate spikes, arrhythmias, and abnormal signal patterns.

## Features

- **Heart Rate Anomaly Detection**: Detects abnormal heart rate spikes and drops using statistical methods (Z-score analysis)
- **Arrhythmia Detection**: Identifies different types of arrhythmias based on annotation symbols
- **Signal Anomaly Detection**: Uses Isolation Forest algorithm to detect anomalous patterns in raw ECG signals
- **Visualization**: Generates comprehensive plots showing ECG signals, heart rate trends, and anomaly markers
- **Comprehensive Reporting**: Generates detailed reports with statistics and anomaly breakdowns

## Setup

### 1. Create and Activate Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

Run the anomaly detection script:

```bash
python anomaly_detection.py
```

This will:
- Load and analyze the first 5 records from the MIT-BIH database
- Detect heart rate anomalies, arrhythmias, and signal anomalies
- Generate detailed reports for each record
- Create visualization plots

### Custom Usage

You can customize the script to analyze specific records:

```python
from anomaly_detection import ECGAnomalyDetector

# Initialize detector
detector = ECGAnomalyDetector(database_path='mit-bih-arrhythmia-database-1.0.0')

# Load a specific record
detector.load_record('100')

# Run anomaly detection
detector.detect_heart_rate_anomalies('100', threshold_std=2.5)
detector.detect_arrhythmia_annotations('100')
detector.detect_signal_anomalies('100')

# Generate report
detector.generate_report('100')

# Visualize results
detector.visualize_record('100', duration=10)
```

### Analyze Multiple Records

```python
# Analyze all records (or specify max_records)
detector.analyze_multiple_records('RECORDS', max_records=10)
```

## Dataset Information

The MIT-BIH Arrhythmia Database contains:
- 48 half-hour excerpts of two-channel ambulatory ECG recordings
- Recordings digitized at 360 samples per second
- Manual annotations for each beat
- Various types of arrhythmias including:
  - Normal beats (N)
  - Premature Ventricular Contractions (V)
  - Atrial Premature Beats (A)
  - And many more

## Output

The script generates:

1. **Console Reports**: Detailed statistics and anomaly counts for each record
2. **Visualization Plots**: PNG files showing:
   - Raw ECG signal with R-peak markers
   - Heart rate over time with anomaly highlights
   - Arrhythmia type distribution

Example output file: `Task_3_output.png`

## Anomaly Detection Methods

### 1. Heart Rate Anomaly Detection
- Calculates heart rate from R-peak intervals
- Uses Z-score analysis to identify outliers
- Threshold: 2.5 standard deviations (configurable)

### 2. Arrhythmia Detection
- Analyzes annotation symbols from the database
- Counts different types of arrhythmias
- Calculates percentages of normal vs abnormal beats

### 3. Signal Anomaly Detection
- Extracts statistical features from sliding windows
- Uses Isolation Forest algorithm
- Identifies anomalous signal segments

## Requirements

- Python 3.8+
- wfdb (Waveform Database library)
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- scipy

## Project Structure

```
Task 3/
├── venv/                          # Virtual environment
├── mit-bih-arrhythmia-database-1.0.0/  # Dataset directory
├── anomaly_detection.py           # Main script
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Notes

- The script processes WFDB (Waveform Database) format files
- ECG signals are sampled at 360 Hz
- Anomaly detection parameters can be adjusted in the code
- Visualization duration can be customized (default: 10 seconds)

## License

This project uses the MIT-BIH Arrhythmia Database which is available for research purposes.

