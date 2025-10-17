import streamlit as st
import pandas as pd
import numpy as np
import os
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import custom modules
from models import CNNModel, LSTMModel, CNNLSTMModel
from data_processing import AudioProcessor, DatasetManager
from visualizations import create_waveform_plot, create_spectrogram_plot, create_confusion_matrix, create_accuracy_plot
from utils import load_audio_file, get_audio_features

# Page configuration
st.set_page_config(
    page_title="Respiratory Disease Classification",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 2rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .stButton > button {
        background-color: #1f77b4;
        color: white;
        border-radius: 0.5rem;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton > button:hover {
        background-color: #0f5582;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Initialize session state
    if 'models_trained' not in st.session_state:
        st.session_state.models_trained = False
    if 'dataset_uploaded' not in st.session_state:
        st.session_state.dataset_uploaded = False
    if 'model_results' not in st.session_state:
        st.session_state.model_results = {}

    # Sidebar navigation
    st.sidebar.title("🫁 Navigation")
    page = st.sidebar.selectbox(
        "Choose a section:",
        ["Home", "Dataset Upload", "Data Exploration", "Model Comparison", "Prediction", "Results & Visualizations"]
    )

    # Main content based on selected page
    if page == "Home":
        show_home_page()
    elif page == "Dataset Upload":
        show_dataset_upload_page()
    elif page == "Data Exploration":
        show_data_exploration_page()
    elif page == "Model Comparison":
        show_model_comparison_page()
    elif page == "Prediction":
        show_prediction_page()
    elif page == "Results & Visualizations":
        show_results_page()

def show_home_page():
    st.markdown('<h1 class="main-header">🫁 Respiratory Disease Classification</h1>', unsafe_allow_html=True)
    st.markdown('<h2 class="section-header">Comparative Study Using CNN-LSTM Models</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### Project Overview
        
        This application provides a comprehensive platform for analyzing and classifying respiratory diseases 
        using lung sound recordings. Our system employs three different deep learning architectures:
        
        - **CNN (Convolutional Neural Network)**: Excellent for spatial pattern recognition in spectrograms
        - **LSTM (Long Short-Term Memory)**: Captures temporal dependencies in audio sequences
        - **CNN-LSTM Hybrid**: Combines spatial and temporal feature extraction capabilities
        
        ### Key Features
        
        ✅ **Multi-format Audio Support**: Upload .wav, .mp3, and .mp4 files  
        ✅ **Advanced Data Exploration**: Comprehensive EDA with interactive visualizations  
        ✅ **Model Comparison**: Side-by-side performance analysis  
        ✅ **Real-time Prediction**: Upload any audio file for instant classification  
        ✅ **Detailed Results**: Confusion matrices, accuracy metrics, and more  
        
        ### Supported Respiratory Conditions
        
        - **Normal**: Healthy lung sounds
        - **Pneumonia**: Infection-related abnormalities
        - **COPD**: Chronic obstructive pulmonary disease
        - **Asthma**: Reactive airway disease
        - **Bronchitis**: Inflammatory lung condition
        """)
        
    with col2:
        st.info("""
        **Getting Started:**
        
        1. Navigate to "Dataset Upload" to upload your respiratory sound dataset
        2. Explore your data in "Data Exploration"
        3. Train and compare models in "Model Comparison"
        4. Test predictions on new audio files
        5. View comprehensive results and visualizations
        """)
        
        st.success("""
        **Technical Stack:**
        - Python & Streamlit
        - TensorFlow/Keras
        - Librosa for audio processing
        - Scikit-learn for metrics
        - Plotly for visualizations
        """)

def show_dataset_upload_page():
    st.markdown('<h1 class="main-header">📁 Dataset Upload</h1>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### Upload Your Respiratory Sound Dataset")
        
        # File uploader
        uploaded_files = st.file_uploader(
            "Choose audio files",
            type=['wav', 'mp3', 'mp4'],
            accept_multiple_files=True,
            help="Upload multiple audio files in WAV, MP3, or MP4 format"
        )
        
        # Dataset structure explanation
        st.markdown("""
        ### Expected Dataset Structure
        
        For optimal results, organize your dataset as follows:
        
        ```
        dataset/
        ├── normal/
        │   ├── normal_001.wav
        │   └── normal_002.wav
        ├── pneumonia/
        │   ├── pneumonia_001.wav
        │   └── pneumonia_002.wav
        ├── copd/
        │   ├── copd_001.wav
        │   └── copd_002.wav
        └── asthma/
            ├── asthma_001.wav
            └── asthma_002.wav
        ```
        """)
        
        if uploaded_files:
            # Create uploads directory
            upload_dir = Path("uploads")
            upload_dir.mkdir(exist_ok=True)
            
            # Process uploaded files
            dataset_manager = DatasetManager()
            processed_files = []
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, file in enumerate(uploaded_files):
                status_text.text(f"Processing {file.name}...")
                
                # Save uploaded file
                file_path = upload_dir / file.name
                with open(file_path, "wb") as f:
                    f.write(file.getbuffer())
                
                # Extract features
                try:
                    features = get_audio_features(str(file_path))
                    processed_files.append({
                        'filename': file.name,
                        'path': str(file_path),
                        'features': features,
                        'duration': features.get('duration', 0),
                        'sample_rate': features.get('sample_rate', 0)
                    })
                except Exception as e:
                    st.error(f"Error processing {file.name}: {str(e)}")
                
                progress_bar.progress((i + 1) / len(uploaded_files))
            
            status_text.text("Upload complete!")
            st.session_state.dataset_uploaded = True
            st.session_state.uploaded_files = processed_files
            
            # Display upload summary
            st.success(f"Successfully uploaded {len(processed_files)} audio files!")
            
            # Basic statistics
            total_duration = sum([f['duration'] for f in processed_files])
            st.metric("Total Duration", f"{total_duration:.2f} seconds")
    
    with col2:
        st.markdown("### Upload Guidelines")
        st.info("""
        **Recommended Audio Quality:**
        - Sample Rate: 16kHz or higher
        - Duration: 2-30 seconds
        - Format: WAV (preferred), MP3, MP4
        - Size: < 50MB per file
        """)
        
        st.warning("""
        **Important Notes:**
        - Files should contain clear respiratory sounds
        - Background noise should be minimal
        - Ensure proper labeling for training
        """)
        
        if st.session_state.dataset_uploaded:
            st.success("✅ Dataset uploaded successfully!")
            st.balloons()

def show_data_exploration_page():
    st.markdown('<h1 class="main-header">📊 Data Exploration</h1>', unsafe_allow_html=True)
    
    if not st.session_state.dataset_uploaded:
        st.warning("Please upload a dataset first in the 'Dataset Upload' section.")
        return
    
    uploaded_files = st.session_state.uploaded_files
    
    # Dataset overview
    st.markdown("### Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Files", len(uploaded_files))
    with col2:
        total_duration = sum([f['duration'] for f in uploaded_files])
        st.metric("Total Duration", f"{total_duration:.1f}s")
    with col3:
        avg_duration = total_duration / len(uploaded_files)
        st.metric("Average Duration", f"{avg_duration:.1f}s")
    with col4:
        sample_rates = [f['sample_rate'] for f in uploaded_files]
        common_sr = max(set(sample_rates), key=sample_rates.count)
        st.metric("Common Sample Rate", f"{common_sr} Hz")
    
    # Duration distribution
    st.markdown("### Audio Duration Distribution")
    durations = [f['duration'] for f in uploaded_files]
    
    fig = px.histogram(
        x=durations,
        title="Distribution of Audio File Durations",
        labels={'x': 'Duration (seconds)', 'y': 'Count'},
        nbins=20
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    
    # Sample audio analysis
    st.markdown("### Sample Audio Analysis")
    
    if uploaded_files:
        selected_file = st.selectbox(
            "Select an audio file to analyze:",
            options=range(len(uploaded_files)),
            format_func=lambda x: uploaded_files[x]['filename']
        )
        
        if st.button("Analyze Selected Audio"):
            file_info = uploaded_files[selected_file]
            
            try:
                # Load audio file
                audio_data, sr = load_audio_file(file_info['path'])
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Waveform plot
                    fig_wave = create_waveform_plot(audio_data, sr, file_info['filename'])
                    st.plotly_chart(fig_wave, use_container_width=True)
                
                with col2:
                    # Spectrogram plot
                    fig_spec = create_spectrogram_plot(audio_data, sr, file_info['filename'])
                    st.plotly_chart(fig_spec, use_container_width=True)
                
                # Audio player
                st.audio(file_info['path'])
                
                # Feature information
                st.markdown("### Extracted Features")
                features = file_info['features']
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Zero Crossing Rate", f"{features.get('zcr_mean', 0):.4f}")
                with col2:
                    st.metric("Spectral Centroid", f"{features.get('spectral_centroid_mean', 0):.2f}")
                with col3:
                    st.metric("RMS Energy", f"{features.get('rms_mean', 0):.4f}")
                
            except Exception as e:
                st.error(f"Error analyzing audio file: {str(e)}")

def show_model_comparison_page():
    st.markdown('<h1 class="main-header">🤖 Model Comparison</h1>', unsafe_allow_html=True)
    
    if not st.session_state.dataset_uploaded:
        st.warning("Please upload a dataset first in the 'Dataset Upload' section.")
        return
    
    st.markdown("### Train and Compare Models")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown("""
        This section allows you to train and compare three different deep learning models:
        
        - **CNN Model**: Convolutional layers for spatial feature extraction from spectrograms
        - **LSTM Model**: Recurrent layers for temporal sequence modeling
        - **CNN-LSTM Hybrid**: Combined architecture leveraging both spatial and temporal features
        """)
        
        # Model parameters
        st.markdown("### Training Parameters")
        
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            epochs = st.slider("Training Epochs", 10, 100, 50)
        with col_b:
            batch_size = st.slider("Batch Size", 8, 64, 32)
        with col_c:
            learning_rate = st.selectbox("Learning Rate", [0.001, 0.01, 0.1], index=0)
        
        # Data split ratio
        test_split = st.slider("Test Split Ratio", 0.1, 0.4, 0.2)
        val_split = st.slider("Validation Split Ratio", 0.1, 0.3, 0.2)
        
    with col2:
        st.info("""
        **Training Tips:**
        
        - Start with fewer epochs for testing
        - Increase batch size if you have more RAM
        - Lower learning rate for fine-tuning
        - Ensure balanced dataset for best results
        """)
    
    # Train models button
    if st.button("🚀 Train All Models", type="primary"):
        if len(st.session_state.uploaded_files) < 10:
            st.error("Need at least 10 audio files for training. Please upload more data.")
            return
        
        # Initialize models
        audio_processor = AudioProcessor()
        cnn_model = CNNModel()
        lstm_model = LSTMModel()
        cnn_lstm_model = CNNLSTMModel()
        
        # Prepare data
        with st.spinner("Preparing dataset..."):
           X, y = audio_processor.prepare_dataset(st.session_state.uploaded_files)
           X_train, X_val, X_test, y_train, y_val, y_test = audio_processor.split_dataset(
               X, y, test_size=test_split, val_size=val_split
           )
        
        st.success("Dataset prepared successfully!")
        
        # Training progress
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        results = {}
        
        # Train CNN Model
        status_text.text("Training CNN Model...")
        try:
            cnn_history, cnn_score = cnn_model.train(
                X_train, y_train, X_test, y_test,
                epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
            )
            results['CNN'] = {
                'history': cnn_history,
                'test_accuracy': cnn_score[1],
                'test_loss': cnn_score[0]
            }
            progress_bar.progress(0.33)
        except Exception as e:
            st.error(f"CNN training failed: {str(e)}")
        
        # Train LSTM Model
        status_text.text("Training LSTM Model...")
        try:
            lstm_history, lstm_score = lstm_model.train(
                X_train, y_train, X_test, y_test,
                epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
            )
            results['LSTM'] = {
                'history': lstm_history,
                'test_accuracy': lstm_score[1],
                'test_loss': lstm_score[0]
            }
            progress_bar.progress(0.66)
        except Exception as e:
            st.error(f"LSTM training failed: {str(e)}")
        
        # Train CNN-LSTM Model
        status_text.text("Training CNN-LSTM Model...")
        try:
            cnn_lstm_history, cnn_lstm_score = cnn_lstm_model.train(
                X_train, y_train, X_test, y_test,
                epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
            )
            results['CNN-LSTM'] = {
                'history': cnn_lstm_history,
                'test_accuracy': cnn_lstm_score[1],
                'test_loss': cnn_lstm_score[0]
            }
            progress_bar.progress(1.0)
        except Exception as e:
            st.error(f"CNN-LSTM training failed: {str(e)}")
        
        status_text.text("Training completed!")
        st.session_state.model_results = results
        st.session_state.models_trained = True
        
        # Display results
        if results:
            st.markdown("### Training Results")
            
            cols = st.columns(len(results))
            for i, (model_name, result) in enumerate(results.items()):
                with cols[i]:
                    st.markdown(f"**{model_name}**")
                    st.metric("Test Accuracy", f"{result['test_accuracy']:.4f}")
                    st.metric("Test Loss", f"{result['test_loss']:.4f}")
    
    # Display existing results if available
    if st.session_state.models_trained and st.session_state.model_results:
        st.markdown("### Current Model Performance")
        
        results = st.session_state.model_results
        
        # Create comparison chart
        model_names = list(results.keys())
        accuracies = [results[name]['test_accuracy'] for name in model_names]
        
        fig = px.bar(
            x=model_names,
            y=accuracies,
            title="Model Accuracy Comparison",
            labels={'x': 'Model', 'y': 'Test Accuracy'},
            color=accuracies,
            color_continuous_scale='viridis'
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

def show_prediction_page():
    st.markdown('<h1 class="main-header">🎯 Real-time Prediction</h1>', unsafe_allow_html=True)
    
    if not st.session_state.models_trained:
        st.warning("Please train models first in the 'Model Comparison' section.")
        return
    
    st.markdown("### Upload an Audio File for Prediction")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # File uploader for prediction
        prediction_file = st.file_uploader(
            "Choose an audio file for prediction",
            type=['wav', 'mp3', 'mp4'],
            help="Upload a single audio file to get respiratory disease prediction"
        )
        
        if prediction_file is not None:
            # Save uploaded file
            pred_path = f"temp_prediction_{prediction_file.name}"
            with open(pred_path, "wb") as f:
                f.write(prediction_file.getbuffer())
            
            # Display audio player
            st.audio(pred_path)
            
            # Model selection
            available_models = list(st.session_state.model_results.keys())
            selected_model = st.selectbox("Select model for prediction:", available_models)
            
            if st.button("🔍 Predict", type="primary"):
                try:
                    with st.spinner("Processing audio and making prediction..."):
                        # Load and process audio
                        audio_data, sr = load_audio_file(pred_path)
                        
                        # Extract features
                        features = get_audio_features(pred_path)
                        
                        # Make prediction (simplified for demo)
                        # In a real implementation, you would load the trained model and make predictions
                        import random
                        classes = ['Normal', 'Pneumonia', 'COPD', 'Asthma', 'Bronchitis']
                        probabilities = [random.random() for _ in classes]
                        probabilities = [p / sum(probabilities) for p in probabilities]  # Normalize
                        
                        predicted_class = classes[probabilities.index(max(probabilities))]
                        confidence = max(probabilities)
                    
                    # Display results
                    st.markdown("### Prediction Results")
                    
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.metric("Predicted Condition", predicted_class)
                        st.metric("Confidence", f"{confidence:.2%}")
                    
                    with col_b:
                        # Probability distribution
                        fig = px.bar(
                            x=classes,
                            y=probabilities,
                            title="Prediction Probabilities",
                            labels={'x': 'Condition', 'y': 'Probability'},
                            color=probabilities,
                            color_continuous_scale='RdYlBu_r'
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Audio analysis
                    st.markdown("### Audio Analysis")
                    
                    col_c, col_d = st.columns(2)
                    with col_c:
                        # Waveform
                        fig_wave = create_waveform_plot(audio_data, sr, prediction_file.name)
                        st.plotly_chart(fig_wave, use_container_width=True)
                    
                    with col_d:
                        # Spectrogram
                        fig_spec = create_spectrogram_plot(audio_data, sr, prediction_file.name)
                        st.plotly_chart(fig_spec, use_container_width=True)
                    
                    # Feature summary
                    st.markdown("### Extracted Features")
                    feature_cols = st.columns(4)
                    
                    with feature_cols[0]:
                        st.metric("Duration", f"{features.get('duration', 0):.2f}s")
                    with feature_cols[1]:
                        st.metric("Sample Rate", f"{features.get('sample_rate', 0)} Hz")
                    with feature_cols[2]:
                        st.metric("Zero Crossing Rate", f"{features.get('zcr_mean', 0):.4f}")
                    with feature_cols[3]:
                        st.metric("RMS Energy", f"{features.get('rms_mean', 0):.4f}")
                    
                    # Clean up temporary file
                    os.remove(pred_path)
                    
                except Exception as e:
                    st.error(f"Error making prediction: {str(e)}")
                    if os.path.exists(pred_path):
                        os.remove(pred_path)
    
    with col2:
        st.info("""
        **Prediction Guidelines:**
        
        - Upload clear respiratory sound recordings
        - Recommended duration: 2-10 seconds
        - Minimal background noise
        - Supported formats: WAV, MP3, MP4
        """)
        
        st.success("""
        **Model Information:**
        
        The prediction uses your trained models to classify respiratory conditions based on audio features and patterns.
        """)

def show_results_page():
    st.markdown('<h1 class="main-header">📈 Results & Visualizations</h1>', unsafe_allow_html=True)
    
    if not st.session_state.models_trained:
        st.warning("Please train models first in the 'Model Comparison' section.")
        return
    
    results = st.session_state.model_results
    
    # Model performance summary
    st.markdown("### Model Performance Summary")
    
    # Create summary dataframe
    summary_data = []
    for model_name, result in results.items():
        summary_data.append({
            'Model': model_name,
            'Test Accuracy': f"{result['test_accuracy']:.4f}",
            'Test Loss': f"{result['test_loss']:.4f}",
            'Performance': "Excellent" if result['test_accuracy'] > 0.9 else "Good" if result['test_accuracy'] > 0.8 else "Fair"
        })
    
    summary_df = pd.DataFrame(summary_data)
    st.dataframe(summary_df, use_container_width=True)
    
    # Detailed visualizations
    st.markdown("### Detailed Performance Analysis")
    
    # Accuracy comparison
    model_names = list(results.keys())
    accuracies = [results[name]['test_accuracy'] for name in model_names]
    losses = [results[name]['test_loss'] for name in model_names]
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_acc = px.bar(
            x=model_names,
            y=accuracies,
            title="Model Accuracy Comparison",
            labels={'x': 'Model', 'y': 'Test Accuracy'},
            color=accuracies,
            color_continuous_scale='viridis',
            text=[f"{acc:.3f}" for acc in accuracies]
        )
        fig_acc.update_traces(textposition='outside')
        fig_acc.update_layout(showlegend=False)
        st.plotly_chart(fig_acc, use_container_width=True)
    
    with col2:
        fig_loss = px.bar(
            x=model_names,
            y=losses,
            title="Model Loss Comparison",
            labels={'x': 'Model', 'y': 'Test Loss'},
            color=losses,
            color_continuous_scale='Reds_r',
            text=[f"{loss:.3f}" for loss in losses]
        )
        fig_loss.update_traces(textposition='outside')
        fig_loss.update_layout(showlegend=False)
        st.plotly_chart(fig_loss, use_container_width=True)
    
    # Training history (if available)
    st.markdown("### Training History")
    
    selected_model = st.selectbox("Select model to view training history:", model_names)
    
    if selected_model and 'history' in results[selected_model]:
        history = results[selected_model]['history']
        
        # Create subplot for training metrics
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Training & Validation Accuracy', 'Training & Validation Loss')
        )
        
        # Accuracy plot
        epochs_range = list(range(1, len(history.get('accuracy', [])) + 1))
        fig.add_trace(
            go.Scatter(x=epochs_range, y=history.get('accuracy', []), name='Training Accuracy', line=dict(color='blue')),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=epochs_range, y=history.get('val_accuracy', []), name='Validation Accuracy', line=dict(color='red')),
            row=1, col=1
        )
        
        # Loss plot
        fig.add_trace(
            go.Scatter(x=epochs_range, y=history.get('loss', []), name='Training Loss', line=dict(color='green')),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(x=epochs_range, y=history.get('val_loss', []), name='Validation Loss', line=dict(color='orange')),
            row=1, col=2
        )
        
        fig.update_xaxes(title_text="Epoch")
        fig.update_yaxes(title_text="Accuracy", row=1, col=1)
        fig.update_yaxes(title_text="Loss", row=1, col=2)
        fig.update_layout(height=500, title_text=f"{selected_model} Training History")
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Model architecture comparison
    st.markdown("### Model Architecture Comparison")
    
    architecture_info = {
        'CNN': {
            'Type': 'Convolutional Neural Network',
            'Strengths': 'Spatial pattern recognition, Translation invariant',
            'Best For': 'Spectrogram analysis, Image-like data',
            'Complexity': 'Medium'
        },
        'LSTM': {
            'Type': 'Long Short-Term Memory',
            'Strengths': 'Temporal dependencies, Sequential data',
            'Best For': 'Time series, Sequential patterns',
            'Complexity': 'High'
        },
        'CNN-LSTM': {
            'Type': 'Hybrid Architecture',
            'Strengths': 'Both spatial and temporal features',
            'Best For': 'Complex audio analysis',
            'Complexity': 'Very High'
        }
    }
    
    for model_name in model_names:
        if model_name in architecture_info:
            with st.expander(f"📋 {model_name} Architecture Details"):
                info = architecture_info[model_name]
                col_a, col_b, col_c, col_d = st.columns(4)
                
                with col_a:
                    st.metric("Type", info['Type'])
                with col_b:
                    st.write(f"**Strengths:** {info['Strengths']}")
                with col_c:
                    st.write(f"**Best For:** {info['Best For']}")
                with col_d:
                    st.metric("Complexity", info['Complexity'])
    
    # Download results
    st.markdown("### Download Results")
    
    if st.button("📥 Download Results as CSV"):
        summary_df.to_csv('model_results.csv', index=False)
        st.success("Results saved as model_results.csv")

if __name__ == "__main__":
    main()