import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings

warnings.filterwarnings('ignore')


def pad_features(features_list, max_len=None):
    """
    Pad each feature vector to the same length with zeros.
    """
    if max_len is None:
        max_len = max(len(f) for f in features_list)
    padded_features = []
    for f in features_list:
        f = np.array(f)
        if len(f) < max_len:
            pad_width = max_len - len(f)
            f = np.pad(f, (0, pad_width), mode='constant')
        else:
            f = f[:max_len]
        padded_features.append(f)
    return np.array(padded_features)


class AudioProcessor:
    """Handle audio file processing and feature extraction"""

    def __init__(self, sample_rate=16000, duration=3.0):
        self.sample_rate = sample_rate
        self.duration = duration
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

    def load_audio(self, file_path):
        """Load audio file with librosa"""
        try:
            audio, sr = librosa.load(file_path, sr=self.sample_rate, duration=self.duration)
            target_length = int(self.sample_rate * self.duration)
            if len(audio) < target_length:
                audio = np.pad(audio, (0, target_length - len(audio)))
            else:
                audio = audio[:target_length]
            return audio, sr
        except Exception as e:
            print(f"Error loading {file_path}: {str(e)}")
            return None, None

    def extract_features(self, audio, sr):
        """Extract comprehensive audio features"""
        try:
            features = {
                'duration': len(audio) / sr,
                'sample_rate': sr
            }

            # Zero Crossing Rate
            zcr = librosa.feature.zero_crossing_rate(audio)
            features['zcr_mean'] = np.mean(zcr)
            features['zcr_std'] = np.std(zcr)

            # RMS Energy
            rms = librosa.feature.rms(y=audio)
            features['rms_mean'] = np.mean(rms)
            features['rms_std'] = np.std(rms)

            # Spectral Centroid
            sc = librosa.feature.spectral_centroid(y=audio, sr=sr)
            features['spectral_centroid_mean'] = np.mean(sc)
            features['spectral_centroid_std'] = np.std(sc)

            # Spectral Rolloff
            sr_roll = librosa.feature.spectral_rolloff(y=audio, sr=sr)
            features['spectral_rolloff_mean'] = np.mean(sr_roll)
            features['spectral_rolloff_std'] = np.std(sr_roll)

            # Spectral Bandwidth
            sbw = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
            features['spectral_bandwidth_mean'] = np.mean(sbw)
            features['spectral_bandwidth_std'] = np.std(sbw)

            # MFCCs
            mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            for i in range(13):
                features[f'mfcc_{i}_mean'] = np.mean(mfccs[i])
                features[f'mfcc_{i}_std'] = np.std(mfccs[i])

            # Chroma
            chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
            features['chroma_mean'] = np.mean(chroma)
            features['chroma_std'] = np.std(chroma)

            # Tonnetz
            tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(audio), sr=sr)
            features['tonnetz_mean'] = np.mean(tonnetz)
            features['tonnetz_std'] = np.std(tonnetz)

            # Tempo
            try:
                tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
                features['tempo'] = tempo
            except:
                features['tempo'] = 0

            # Spectral Contrast
            sp_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
            features['spectral_contrast_mean'] = np.mean(sp_contrast)
            features['spectral_contrast_std'] = np.std(sp_contrast)

            return features

        except Exception as e:
            print(f"Error extracting features: {str(e)}")
            return {}

    def prepare_dataset(self, file_list, extract_labels_from_filename=True):
        """Prepare dataset from list of audio files"""
        features_list = []
        labels_list = []

        for file_info in file_list:
            file_path = file_info['path']
            audio, sr = self.load_audio(file_path)
            if audio is None:
                continue

            features = self.extract_features(audio, sr)
            if not features:
                continue

            # Flatten features to 1D list
            feature_vector = []
            for v in features.values():
                if isinstance(v, (list, tuple, np.ndarray)):
                    feature_vector.extend(np.array(v).flatten())
                else:
                    feature_vector.append(v)

            features_list.append(feature_vector)

            if extract_labels_from_filename:
                filename = file_info['filename'].lower()
                if 'normal' in filename:
                    label = 'normal'
                elif 'pneumonia' in filename:
                    label = 'pneumonia'
                elif 'copd' in filename:
                    label = 'copd'
                elif 'asthma' in filename:
                    label = 'asthma'
                elif 'bronchitis' in filename:
                    label = 'bronchitis'
                else:
                    label = 'unknown'
            else:
                label = file_info.get('label', 'unknown')

            labels_list.append(label)

        features_list_padded = pad_features(features_list)

        X = np.array(features_list_padded)
        y = np.array(labels_list)

        y_encoded = self.label_encoder.fit_transform(y)
        X_scaled = self.scaler.fit_transform(X)

        return X_scaled, y_encoded

    def split_dataset(self, X, y, test_size=0.2, val_size=0.2, random_state=42):
        """Split dataset into train, validation, and test sets"""
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        val_size_adj = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adj, random_state=random_state, stratify=y_temp
        )
        return X_train, X_val, X_test, y_train, y_val, y_test


class DatasetManager:
    """Manage dataset operations"""

    def __init__(self):
        self.dataset_info = {}

    def analyze_dataset(self, file_list):
        analysis = {
            'total_files': len(file_list),
            'file_formats': {},
            'duration_stats': {},
            'sample_rate_stats': {},
            'label_distribution': {}
        }

        durations = []
        sample_rates = []
        labels = []

        for file_info in file_list:
            ext = file_info['filename'].split('.')[-1].lower()
            analysis['file_formats'][ext] = analysis['file_formats'].get(ext, 0) + 1

            if 'features' in file_info:
                duration = file_info['features'].get('duration', 0)
                sr = file_info['features'].get('sample_rate', 0)
                if duration > 0:
                    durations.append(duration)
                if sr > 0:
                    sample_rates.append(sr)

            filename = file_info['filename'].lower()
            label = 'unknown'
            for cond in ['normal', 'pneumonia', 'copd', 'asthma', 'bronchitis']:
                if cond in filename:
                    label = cond
                    break
            labels.append(label)

        if durations:
            analysis['duration_stats'] = {
                'mean': np.mean(durations),
                'std': np.std(durations),
                'min': np.min(durations),
                'max': np.max(durations),
                'median': np.median(durations)
            }

        if sample_rates:
            analysis['sample_rate_stats'] = {
                'unique_rates': list(set(sample_rates)),
                'most_common': max(set(sample_rates), key=sample_rates.count)
            }

        unique_labels, counts = np.unique(labels, return_counts=True)
        analysis['label_distribution'] = dict(zip(unique_labels, counts))

        return analysis

    def validate_dataset(self, file_list, min_files_per_class=3):
        issues = []
        if len(file_list) < 10:
            issues.append("Dataset too small. Need at least 10 files for training.")

        labels = []
        for file_info in file_list:
            filename = file_info['filename'].lower()
            label = 'unknown'
            for cond in ['normal', 'pneumonia', 'copd', 'asthma', 'bronchitis']:
                if cond in filename:
                    label = cond
                    break
            labels.append(label)

        unique_labels, counts = np.unique(labels, return_counts=True)
        label_counts = dict(zip(unique_labels, counts))

        for label, count in label_counts.items():
            if count < min_files_per_class:
                issues.append(f"Class '{label}' has only {count} samples. Need at least {min_files_per_class}.")

        if 'unknown' in label_counts:
            issues.append(f"Found {label_counts['unknown']} files with unrecognized labels.")

        return len(issues) == 0, issues
