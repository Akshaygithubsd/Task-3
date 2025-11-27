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



