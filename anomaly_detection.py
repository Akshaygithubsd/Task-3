"""
Anomaly Detection in Wellness Data - MIT-BIH Arrhythmia Database
Detects anomalies in ECG signals including heart rate spikes, arrhythmias, and abnormal patterns.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from scipy import signal
from scipy.stats import zscore
import wfdb

# Setting style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 8)


class ECGAnomalyDetector:
    """Detects anomalies in ECG signals from MIT-BIH Arrhythmia Database."""
    
    def __init__(self, database_path='mit-bih-arrhythmia-database-1.0.0'):
        """
        Initialize the anomaly detector.
        
        Args:
            database_path: Path to the MIT-BIH database directory
        """
        self.database_path = database_path
        self.records = []
        self.ecg_data = {}
        self.annotations = {}
        self.anomalies = {}
        
    def load_record(self, record_name):
        """
        Load a single ECG record from the database.
        
        Args:
            record_name: Name of the record (e.g., '100')
        """
        try:
            # Read the record
            record_path = os.path.join(self.database_path, record_name)
            record = wfdb.rdrecord(record_path)
            annotation = wfdb.rdann(record_path, 'atr')
            
            # Storingdata
            self.ecg_data[record_name] = {
                'signal': record.p_signal,
                'sampling_rate': record.fs,
                'signal_names': record.sig_name,
                'units': record.units,
                'length': record.sig_len
            }
            
            self.annotations[record_name] = {
                'sample': annotation.sample,
                'symbol': annotation.symbol,
                'aux_note': annotation.aux_note if hasattr(annotation, 'aux_note') else None
            }
            
            print(f"Loaded record {record_name}: {record.sig_len} samples at {record.fs} Hz")
            return True
            
        except Exception as e:
            print(f"Error loading record {record_name}: {e}")
            return False
    
    def calculate_heart_rate(self, r_peaks, sampling_rate):
        """
        Calculate heart rate from R-peak locations.
        
        Args:
            r_peaks: Array of R-peak sample indices
            sampling_rate: Sampling rate in Hz
            
        Returns:
            Array of heart rate values in BPM
        """
        if len(r_peaks) < 2:
            return np.array([])
        
        # Calculate RR intervals (time between consecutive R-peaks)
        rr_intervals = np.diff(r_peaks) / sampling_rate  # in seconds
        
        # Calculate heart rate from RR intervals (60 seconds / RR interval)
        heart_rate = 60.0 / rr_intervals  # BPM
        
        return heart_rate
    
    def detect_heart_rate_anomalies(self, record_name, threshold_std=2.5):
        """
        Detect heart rate anomalies (spikes, drops) using statistical methods.
        
        Args:
            record_name: Name of the record
            threshold_std: Number of standard deviations for anomaly threshold
        """
        if record_name not in self.annotations:
            print(f"Record {record_name} not loaded")
            return
        
        annotation = self.annotations[record_name]
        ecg_info = self.ecg_data[record_name]
        sampling_rate = ecg_info['sampling_rate']
        
        # Extract R-peaks (normal beats are typically marked with 'N')
        r_peaks = annotation['sample']
        
        # Calculate heart rate
        heart_rate = self.calculate_heart_rate(r_peaks, sampling_rate)
        
        if len(heart_rate) == 0:
            print(f"No heart rate data for {record_name}")
            return
        
        # Detect anomalies using Z-score
        z_scores = np.abs(zscore(heart_rate))
        anomalies = z_scores > threshold_std
        
        # Store results
        self.anomalies[record_name] = {
            'heart_rate': heart_rate,
            'r_peaks': r_peaks[1:],  # Align with heart_rate length
            'z_scores': z_scores,
            'anomaly_flags': anomalies,
            'anomaly_count': np.sum(anomalies),
            'mean_hr': np.mean(heart_rate),
            'std_hr': np.std(heart_rate),
            'min_hr': np.min(heart_rate),
            'max_hr': np.max(heart_rate)
        }
        
        print(f"\nRecord {record_name} - Heart Rate Analysis:")
        print(f"  Mean HR: {np.mean(heart_rate):.2f} BPM")
        print(f"  Std HR: {np.std(heart_rate):.2f} BPM")
        print(f"  Min HR: {np.min(heart_rate):.2f} BPM")
        print(f"  Max HR: {np.max(heart_rate):.2f} BPM")
        print(f"  Anomalies detected: {np.sum(anomalies)} ({100*np.sum(anomalies)/len(anomalies):.2f}%)")
    
    def detect_arrhythmia_annotations(self, record_name):
        """
        Detect anomalies based on annotation symbols (arrhythmia types).
        
        Args:
            record_name: Name of the record
        """
        if record_name not in self.annotations:
            return
        
        annotation = self.annotations[record_name]
        symbols = annotation['symbol']
        
        # Common arrhythmia symbols in MIT-BIH database
        # N = Normal, V = Premature Ventricular Contraction, A = Atrial Premature Beat, etc.
        arrhythmia_types = {}
        for symbol in symbols:
            if symbol not in arrhythmia_types:
                arrhythmia_types[symbol] = 0
            arrhythmia_types[symbol] += 1
        
        # Storing arrhythmia information
        if record_name not in self.anomalies:
            self.anomalies[record_name] = {}
        
        self.anomalies[record_name]['arrhythmia_types'] = arrhythmia_types
        self.anomalies[record_name]['total_beats'] = len(symbols)
        self.anomalies[record_name]['normal_beats'] = arrhythmia_types.get('N', 0)
        self.anomalies[record_name]['abnormal_beats'] = len(symbols) - arrhythmia_types.get('N', 0)
        
        print(f"\nRecord {record_name} - Arrhythmia Analysis:")
        print(f"  Total beats: {len(symbols)}")
        print(f"  Normal beats (N): {arrhythmia_types.get('N', 0)}")
        print(f"  Abnormal beats: {len(symbols) - arrhythmia_types.get('N', 0)}")
        print(f"  Arrhythmia types found:")
        for symbol, count in sorted(arrhythmia_types.items()):
            if symbol != 'N':
                print(f"    {symbol}: {count} ({100*count/len(symbols):.2f}%)")
    
    def detect_signal_anomalies(self, record_name, channel=0, window_size=1000):
        """
        Detect anomalies in the raw ECG signal using Isolation Forest.
        
        Args:
            record_name: Name of the record
            channel: Signal channel to analyze (default: 0)
            window_size: Size of sliding window for feature extraction
        """
        if record_name not in self.ecg_data:
            return
        
        ecg_info = self.ecg_data[record_name]
        signal_data = ecg_info['signal'][:, channel]
        sampling_rate = ecg_info['sampling_rate']
        
        # Extracting features from sliding windows
        features = []
        for i in range(0, len(signal_data) - window_size, window_size // 2):
            window = signal_data[i:i + window_size]
            features.append([
                np.mean(window),
                np.std(window),
                np.max(window),
                np.min(window),
                np.median(window),
                np.percentile(window, 25),
                np.percentile(window, 75),
                signal.find_peaks(window, height=np.mean(window) + np.std(window))[0].size
            ])
        
        if len(features) == 0:
            return
        
        features = np.array(features)
        
        # Standardizing features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # Apply Isolation Forest for anomaly detection
        isolation_forest = IsolationForest(contamination=0.1, random_state=42)
        anomaly_labels = isolation_forest.fit_predict(features_scaled)
        
        # Storing results
        if record_name not in self.anomalies:
            self.anomalies[record_name] = {}
        
        self.anomalies[record_name]['signal_anomalies'] = {
            'anomaly_labels': anomaly_labels,
            'anomaly_windows': np.where(anomaly_labels == -1)[0],
            'anomaly_count': np.sum(anomaly_labels == -1),
            'features': features
        }
        
        print(f"\nRecord {record_name} - Signal Anomaly Detection:")
        print(f"  Anomalous windows detected: {np.sum(anomaly_labels == -1)} "
              f"({100*np.sum(anomaly_labels == -1)/len(anomaly_labels):.2f}%)")
    
    def visualize_record(self, record_name, duration=10, channel=0):
        """
        Visualize ECG signal with detected anomalies.
        
        Args:
            record_name: Name of the record
            duration: Duration in seconds to visualize
            channel: Signal channel to visualize
        """
        if record_name not in self.ecg_data:
            print(f"Record {record_name} not loaded")
            return
        
        ecg_info = self.ecg_data[record_name]
        signal_data = ecg_info['signal'][:, channel]
        sampling_rate = ecg_info['sampling_rate']
        signal_name = ecg_info['signal_names'][channel]
        unit = ecg_info['units'][channel]
        
        # Limit to specified duration
        max_samples = int(duration * sampling_rate)
        signal_data = signal_data[:max_samples]
        time_axis = np.arange(len(signal_data)) / sampling_rate
        
        # Create figure with subplots
        fig, axes = plt.subplots(3, 1, figsize=(15, 12))
        fig.suptitle(f'ECG Anomaly Detection - Record {record_name} ({signal_name})', 
                     fontsize=16, fontweight='bold')
        
        # Plot 1: Raw ECG Signal
        axes[0].plot(time_axis, signal_data, linewidth=0.5, color='blue', alpha=0.7)
        axes[0].set_title('Raw ECG Signal', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Time (seconds)')
        axes[0].set_ylabel(f'Amplitude ({unit})')
        axes[0].grid(True, alpha=0.3)
        
        # Mark R peaks if available
        if record_name in self.annotations:
            annotation = self.annotations[record_name]
            r_peaks = annotation['sample']
            r_peaks = r_peaks[r_peaks < len(signal_data)]
            if len(r_peaks) > 0:
                r_peak_times = r_peaks / sampling_rate
                r_peak_values = signal_data[r_peaks]
                axes[0].scatter(r_peak_times, r_peak_values, color='red', 
                              s=30, marker='v', label='R-peaks', zorder=5)
                axes[0].legend()
        
        # Plot 2: Heart Rate Over Time
        if record_name in self.anomalies and 'heart_rate' in self.anomalies[record_name]:
            hr_data = self.anomalies[record_name]
            heart_rate = hr_data['heart_rate']
            r_peaks = hr_data['r_peaks']
            anomalies = hr_data['anomaly_flags']
            
            # Limit to duration
            valid_indices = r_peaks < len(signal_data)
            heart_rate = heart_rate[valid_indices]
            r_peaks = r_peaks[valid_indices]
            anomalies = anomalies[valid_indices]
            
            if len(heart_rate) > 0:
                hr_times = r_peaks / sampling_rate
                hr_times = hr_times[hr_times < duration]
                heart_rate = heart_rate[:len(hr_times)]
                anomalies = anomalies[:len(hr_times)]
                
                axes[1].plot(hr_times, heart_rate, 'b-', linewidth=1.5, label='Heart Rate', alpha=0.7)
                axes[1].axhline(y=hr_data['mean_hr'], color='green', linestyle='--', 
                              label=f"Mean: {hr_data['mean_hr']:.1f} BPM", alpha=0.7)
                axes[1].axhline(y=hr_data['mean_hr'] + hr_data['std_hr'] * 2.5, 
                              color='orange', linestyle='--', label='Anomaly Threshold', alpha=0.7)
                axes[1].axhline(y=hr_data['mean_hr'] - hr_data['std_hr'] * 2.5, 
                              color='orange', linestyle='--', alpha=0.7)
                
                # Highlight anomalies
                if np.any(anomalies):
                    axes[1].scatter(hr_times[anomalies], heart_rate[anomalies], 
                                  color='red', s=50, marker='x', label='Anomalies', zorder=5)
                
                axes[1].set_title('Heart Rate Over Time with Anomaly Detection', 
                                fontsize=12, fontweight='bold')
                axes[1].set_xlabel('Time (seconds)')
                axes[1].set_ylabel('Heart Rate (BPM)')
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)
        
        # Plot 3: Arrhythmia Types Distribution
        if record_name in self.anomalies and 'arrhythmia_types' in self.anomalies[record_name]:
            arr_types = self.anomalies[record_name]['arrhythmia_types']
            symbols = list(arr_types.keys())
            counts = list(arr_types.values())
            
            colors = ['green' if s == 'N' else 'red' for s in symbols]
            axes[2].bar(symbols, counts, color=colors, alpha=0.7)
            axes[2].set_title('Arrhythmia Types Distribution', fontsize=12, fontweight='bold')
            axes[2].set_xlabel('Annotation Symbol')
            axes[2].set_ylabel('Count')
            axes[2].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'anomaly_detection_{record_name}.png', dpi=150, bbox_inches='tight')
        print(f"\nVisualization saved as 'anomaly_detection_{record_name}.png'")
        plt.show()
    
    def generate_report(self, record_name):
        """
        Generate a comprehensive anomaly detection report.
        
        Args:
            record_name: Name of the record
        """
        if record_name not in self.anomalies:
            print(f"No anomaly data for record {record_name}")
            return
        
        print("\n" + "="*70)
        print(f"ANOMALY DETECTION REPORT - Record {record_name}")
        print("="*70)
        
        anomaly_data = self.anomalies[record_name]
        
        # Heart Rate Statistics
        if 'heart_rate' in anomaly_data:
            print("\n--- Heart Rate Analysis ---")
            print(f"Mean Heart Rate: {anomaly_data['mean_hr']:.2f} BPM")
            print(f"Standard Deviation: {anomaly_data['std_hr']:.2f} BPM")
            print(f"Minimum Heart Rate: {anomaly_data['min_hr']:.2f} BPM")
            print(f"Maximum Heart Rate: {anomaly_data['max_hr']:.2f} BPM")
            print(f"Anomalies Detected: {anomaly_data['anomaly_count']} "
                  f"({100*anomaly_data['anomaly_count']/len(anomaly_data['heart_rate']):.2f}%)")
        
        # Arrhythmia Analysis
        if 'arrhythmia_types' in anomaly_data:
            print("\n--- Arrhythmia Analysis ---")
            print(f"Total Beats: {anomaly_data['total_beats']}")
            print(f"Normal Beats: {anomaly_data['normal_beats']} "
                  f"({100*anomaly_data['normal_beats']/anomaly_data['total_beats']:.2f}%)")
            print(f"Abnormal Beats: {anomaly_data['abnormal_beats']} "
                  f"({100*anomaly_data['abnormal_beats']/anomaly_data['total_beats']:.2f}%)")
            
            print("\nArrhythmia Breakdown:")
            for symbol, count in sorted(anomaly_data['arrhythmia_types'].items(), 
                                      key=lambda x: x[1], reverse=True):
                percentage = 100 * count / anomaly_data['total_beats']
                symbol_name = self._get_symbol_name(symbol)
                print(f"  {symbol} ({symbol_name}): {count} ({percentage:.2f}%)")
        
        # Signal Anomalies
        if 'signal_anomalies' in anomaly_data:
            sig_anom = anomaly_data['signal_anomalies']
            print("\n--- Signal Anomaly Detection ---")
            print(f"Anomalous Windows: {sig_anom['anomaly_count']}")
        
        print("\n" + "="*70)
    
    def _get_symbol_name(self, symbol):
        """Get human-readable name for annotation symbol."""
        symbol_names = {
            'N': 'Normal',
            'V': 'Premature Ventricular Contraction',
            'A': 'Atrial Premature Beat',
            'F': 'Fusion of Ventricular and Normal',
            'Q': 'Unclassifiable',
            'L': 'Left Bundle Branch Block',
            'R': 'Right Bundle Branch Block',
            'a': 'Aberrated Atrial Premature',
            'J': 'Nodal (Junctional) Escape',
            'E': 'Ventricular Escape',
            '/': 'Paced',
            'f': 'Fusion of Paced and Normal'
        }
        return symbol_names.get(symbol, 'Unknown')
    
    def analyze_multiple_records(self, record_list, max_records=None):
        """
        Analyze multiple records from the database.
        
        Args:
            record_list: List of record names or path to RECORDS file
            max_records: Maximum number of records to analyze (None for all)
        """
        # Load record list
        if isinstance(record_list, str):
            records_file = os.path.join(self.database_path, record_list)
            if os.path.exists(records_file):
                with open(records_file, 'r') as f:
                    records = [line.strip() for line in f if line.strip()]
            else:
                print(f"Records file not found: {records_file}")
                return
        else:
            records = record_list
        
        if max_records:
            records = records[:max_records]
        
        print(f"Analyzing {len(records)} records...")
        
        summary_stats = {
            'total_records': len(records),
            'successful_loads': 0,
            'total_anomalies': 0,
            'records_with_anomalies': 0
        }
        
        for record_name in records:
            print(f"\n{'='*70}")
            print(f"Processing Record: {record_name}")
            print(f"{'='*70}")
            
            if self.load_record(record_name):
                summary_stats['successful_loads'] += 1
                
                # Run all detection methods
                self.detect_heart_rate_anomalies(record_name)
                self.detect_arrhythmia_annotations(record_name)
                self.detect_signal_anomalies(record_name)
                
                # Generate report
                self.generate_report(record_name)
                
                # Count anomalies
                if record_name in self.anomalies:
                    if 'anomaly_count' in self.anomalies[record_name]:
                        summary_stats['total_anomalies'] += self.anomalies[record_name]['anomaly_count']
                        if self.anomalies[record_name]['anomaly_count'] > 0:
                            summary_stats['records_with_anomalies'] += 1
        
        # Print summary
        print("\n" + "="*70)
        print("ANALYSIS SUMMARY")
        print("="*70)
        print(f"Total Records: {summary_stats['total_records']}")
        print(f"Successfully Loaded: {summary_stats['successful_loads']}")
        print(f"Records with Anomalies: {summary_stats['records_with_anomalies']}")
        print(f"Total Anomalies Detected: {summary_stats['total_anomalies']}")
        print("="*70)


def main():
    """Main function to run anomaly detection."""
    # Initialize detector
    detector = ECGAnomalyDetector(database_path='mit-bih-arrhythmia-database-1.0.0')
    
    # Example: Analyze a few records
    print("ECG Anomaly Detection System")
    print("="*70)
    
    # Analyze first 5 records
    detector.analyze_multiple_records('RECORDS', max_records=5)
    
    # Visualize a specific record
    print("\n" + "="*70)
    print("Generating visualizations...")
    print("="*70)
    
    # Visualize record 100 as an example
    if '100' in detector.ecg_data:
        detector.visualize_record('100', duration=10)


if __name__ == "__main__":
    main()

