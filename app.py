import joblib
import librosa
import soundfile as sf
import numpy as np
import streamlit as st

# Load the trained model
model = joblib.load('emotion_recognition_model.pkl')

# Optionally, load the scaler if you're using one
# scaler = joblib.load('scaler.pkl')  # Uncomment if you use a scaler for feature scaling

# Function to extract features from the uploaded file
def extract_feature(file):
    with sf.SoundFile(file) as sound_file:
        X = sound_file.read(dtype="float32")
        sample_rate = sound_file.samplerate
        result = np.array([])

        # Extract MFCC, Chroma, and Mel features
        mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=40).T, axis=0)
        result = np.hstack((result, mfccs))

        stft = np.abs(librosa.stft(X))
        chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
        result = np.hstack((result, chroma))

        mel = np.mean(librosa.feature.melspectrogram(y=X, sr=sample_rate).T, axis=0)
        result = np.hstack((result, mel))

        return result

# Streamlit file uploader
st.title("Speech Emotion Recognition")
audio_file = st.file_uploader("Upload Audio File", type=["wav"])

if audio_file is not None:
    st.audio(audio_file, format="audio/wav")
    
    # Extract features from the uploaded file
    features = extract_feature(audio_file)

    # Reshape and predict using the loaded model
    features = features.reshape(1, -1)  # Reshape for single prediction

    # Predict the emotion
    emotion = model.predict(features)
    st.write(f"Predicted Emotion: {emotion[0]}")
