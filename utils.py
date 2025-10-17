import librosa
import numpy as np
import pandas as pd
import os
from pathlib import Path
import soundfile as sf
from pydub import AudioSegment
import warnings
warnings.filterwarnings('ignore')

def load_audio_file(file_path, sample_rate=16000, duration=None):
    """Load audio file with multiple format support"""
    try:
        file_path = Path(file_path)
        
        # Check if file exists
        if not file_path.exists():
            raise FileNotFoundError(f"Audio file not found: {file_path}")
        
        # Get file extension
        ext = file_path.suffix.lower()
        
        if ext in ['.wav', '.flac']:
            # Load directly with librosa
            audio, sr = librosa.load(str(file_path), sr=sample_rate, duration=duration)
        
        elif ext in ['.mp3', '.mp4', '.m4a', '.aac']:
            # Convert to wav first using pydub
            audio_segment = AudioSegment.from_file(str(file_path))
            
            # Convert to mono and set sample rate
            audio_segment = audio_segment.set_channels(1)
            if sample_rate:
                audio_segment = audio_segment.set_frame_rate(sample_rate)
            
            # Convert to numpy array
            samples = audio_segment.get_array_of_samples()
            audio = np.array(samples).astype(np.float32) / 32768.0  # Normalize to [-1, 1]
            sr = audio_segment.frame_rate
            
            # Apply duration limit if specified
            if duration and len(audio) > duration * sr:
                audio = audio[:int(duration * sr)]
        
        else:
            raise ValueError(f"Unsupported audio format: {ext}")
        
        # Ensure audio is not empty
        if len(audio) == 0:
            raise ValueError("Audio file is empty")
        
        return audio, sr
        
    except Exception as e:
        print(f"Error loading audio file {file_path}: {str(e)}")
        return None, None

def save_audio_file(audio, sample_rate, output_path, format='wav'):
    """Save audio data to file"""
    try:
        output_path = Path(output_path)
        
        if format.lower() == 'wav':
            sf.write(str(output_path), audio, sample_rate)
        else:
            # Use pydub for other formats
            # Convert numpy array to AudioSegment
            audio_int16 = (audio * 32767).astype(np.int16)
            audio_segment = AudioSegment(
                audio_int16.tobytes(),
                frame_rate=sample_rate,
                sample_width=2,
                channels=1
            )
            audio_segment.export(str(output_path), format=format)
        
        return True
        
    except Exception as e:
        print(f"Error saving audio file: {str(e)}")
        return False

def get_audio_features(file_path, sample_rate=16000):
    """Extract comprehensive audio features from file"""
    try:
        # Load audio
        audio, sr = load_audio_file(file_path, sample_rate=sample_rate)
        if audio is None:
            return {}
        
        features = {}
        
        # Basic properties
        features['duration'] = len(audio) / sr
        features['sample_rate'] = sr
        features['num_samples'] = len(audio)
        
        # Amplitude features
        features['max_amplitude'] = float(np.max(np.abs(audio)))
        features['mean_amplitude'] = float(np.mean(np.abs(audio)))
        features['std_amplitude'] = float(np.std(audio))
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)
        features['zcr_mean'] = float(np.mean(zcr))
        features['zcr_std'] = float(np.std(zcr))
        
        # Root Mean Square Energy
        rms = librosa.feature.rms(y=audio)
        features['rms_mean'] = float(np.mean(rms))
        features['rms_std'] = float(np.std(rms))
        
        # Spectral features
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        features['spectral_centroid_mean'] = float(np.mean(spectral_centroid))
        features['spectral_centroid_std'] = float(np.std(spectral_centroid))
        
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
        features['spectral_bandwidth_mean'] = float(np.mean(spectral_bandwidth))
        features['spectral_bandwidth_std'] = float(np.std(spectral_bandwidth))
        
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
        features['spectral_rolloff_mean'] = float(np.mean(spectral_rolloff))
        features['spectral_rolloff_std'] = float(np.std(spectral_rolloff))
        
        # MFCC features
        mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        for i in range(min(13, mfccs.shape[0])):
            features[f'mfcc_{i}_mean'] = float(np.mean(mfccs[i]))
            features[f'mfcc_{i}_std'] = float(np.std(mfccs[i]))
        
        # Tempo
        try:
            tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
            features['tempo'] = float(tempo)
        except:
            features['tempo'] = 0.0
        
        # Chroma features
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        features['chroma_mean'] = float(np.mean(chroma))
        features['chroma_std'] = float(np.std(chroma))
        
        # Spectral contrast
        contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)
        features['spectral_contrast_mean'] = float(np.mean(contrast))
        features['spectral_contrast_std'] = float(np.std(contrast))
        
        return features
        
    except Exception as e:
        print(f"Error extracting features from {file_path}: {str(e)}")
        return {}

def normalize_audio(audio, target_level=-20.0):
    """Normalize audio to target level in dB"""
    try:
        # Calculate RMS
        rms = np.sqrt(np.mean(audio**2))
        if rms == 0:
            return audio
        
        # Calculate current level in dB
        current_level = 20 * np.log10(rms)
        
        # Calculate gain needed
        gain_db = target_level - current_level
        gain_linear = 10**(gain_db / 20)
        
        # Apply gain
        normalized_audio = audio * gain_linear
        
        # Clip to prevent clipping
        normalized_audio = np.clip(normalized_audio, -1.0, 1.0)
        
        return normalized_audio
        
    except Exception as e:
        print(f"Error normalizing audio: {str(e)}")
        return audio

def remove_silence(audio, sr, threshold=0.01, frame_length=2048, hop_length=512):
    """Remove silence from audio"""
    try:
        # Calculate frame-wise RMS
        rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]
        
        # Find frames above threshold
        frames_above_threshold = rms > threshold
        
        # Convert frame indices to sample indices
        sample_indices = librosa.frames_to_samples(
            np.where(frames_above_threshold)[0], 
            hop_length=hop_length
        )
        
        if len(sample_indices) == 0:
            return audio  # Return original if no frames above threshold
        
        # Extract audio segments above threshold
        start_sample = sample_indices[0]
        end_sample = min(sample_indices[-1] + hop_length, len(audio))
        
        trimmed_audio = audio[start_sample:end_sample]
        
        return trimmed_audio if len(trimmed_audio) > 0 else audio
        
    except Exception as e:
        print(f"Error removing silence: {str(e)}")
        return audio

def apply_noise_reduction(audio, sr, stationary=True, prop_decrease=1.0):
    """Apply basic noise reduction"""
    try:
        # Simple high-pass filter to remove low-frequency noise
        from scipy.signal import butter, filtfilt
        
        # High-pass filter at 100 Hz
        nyquist = sr / 2
        low_cutoff = 100 / nyquist
        
        if low_cutoff < 1.0:
            b, a = butter(5, low_cutoff, btype='high')
            filtered_audio = filtfilt(b, a, audio)
        else:
            filtered_audio = audio
        
        return filtered_audio
        
    except Exception as e:
        print(f"Error applying noise reduction: {str(e)}")
        return audio

def augment_audio(audio, sr, augmentation_type='noise'):
    """Apply data augmentation to audio"""
    try:
        if augmentation_type == 'noise':
            # Add white noise
            noise_factor = 0.005
            noise = np.random.normal(0, noise_factor, len(audio))
            return audio + noise
            
        elif augmentation_type == 'pitch_shift':
            # Pitch shifting
            n_steps = np.random.uniform(-2, 2)
            return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)
            
        elif augmentation_type == 'time_stretch':
            # Time stretching
            rate = np.random.uniform(0.8, 1.2)
            return librosa.effects.time_stretch(audio, rate=rate)
            
        elif augmentation_type == 'volume':
            # Volume adjustment
            factor = np.random.uniform(0.7, 1.3)
            return audio * factor
            
        else:
            return audio
            
    except Exception as e:
        print(f"Error applying augmentation: {str(e)}")
        return audio

def validate_audio_file(file_path, min_duration=0.5, max_duration=30.0):
    """Validate audio file for processing"""
    try:
        audio, sr = load_audio_file(file_path)
        if audio is None:
            return False, "Cannot load audio file"
        
        duration = len(audio) / sr
        
        if duration < min_duration:
            return False, f"Audio too short: {duration:.2f}s (minimum: {min_duration}s)"
        
        if duration > max_duration:
            return False, f"Audio too long: {duration:.2f}s (maximum: {max_duration}s)"
        
        # Check for valid audio content
        if np.all(audio == 0):
            return False, "Audio contains only silence"
        
        if np.max(np.abs(audio)) < 0.001:
            return False, "Audio level too low"
        
        return True, "Valid audio file"
        
    except Exception as e:
        return False, f"Validation error: {str(e)}"

def create_dataset_summary(file_list):
    """Create summary statistics for uploaded dataset"""
    summary = {
        'total_files': len(file_list),
        'valid_files': 0,
        'total_duration': 0,
        'file_formats': {},
        'sample_rates': {},
        'durations': [],
        'labels': {}
    }
    
    for file_info in file_list:
        try:
            # File format
            ext = Path(file_info['filename']).suffix.lower()
            summary['file_formats'][ext] = summary['file_formats'].get(ext, 0) + 1
            
            # Extract features if available
            if 'features' in file_info:
                features = file_info['features']
                
                if 'duration' in features:
                    duration = features['duration']
                    summary['total_duration'] += duration
                    summary['durations'].append(duration)
                
                if 'sample_rate' in features:
                    sr = features['sample_rate']
                    summary['sample_rates'][sr] = summary['sample_rates'].get(sr, 0) + 1
                
                summary['valid_files'] += 1
            
            # Extract label from filename
            filename = file_info['filename'].lower()
            label = 'unknown'
            for condition in ['normal', 'pneumonia', 'copd', 'asthma', 'bronchitis']:
                if condition in filename:
                    label = condition
                    break
            
            summary['labels'][label] = summary['labels'].get(label, 0) + 1
            
        except Exception as e:
            print(f"Error processing file {file_info.get('filename', 'unknown')}: {str(e)}")
    
    # Calculate statistics
    if summary['durations']:
        summary['avg_duration'] = np.mean(summary['durations'])
        summary['min_duration'] = np.min(summary['durations'])
        summary['max_duration'] = np.max(summary['durations'])
        summary['std_duration'] = np.std(summary['durations'])
    
    return summary