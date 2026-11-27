import argparse
from pathlib import Path

import joblib
import librosa
import numpy as np
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model


# Muat SVM yang sudah dilatih di Colab
model_path = Path(__file__).with_name("accent_best_13_tuned.joblib")
bundle = joblib.load(model_path)
classifier = bundle["model"]

# Bagian dari sel ke-19: muat wav2vec sesuai konfigurasi saat training
config = bundle["feature_config"]
checkpoint = config["checkpoint"]
revision = config.get("revision")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

w2v_processor = AutoFeatureExtractor.from_pretrained(checkpoint, revision=revision)
w2v_model = Wav2Vec2Model.from_pretrained(checkpoint, revision=revision).to(device)
w2v_model.eval()
w2v_model.requires_grad_(False)


# Bagian dari sel ke-20: ambil fitur dari satu rekaman
@torch.inference_mode()
def extract_wav2vec(audio_path):
    audio, sr = librosa.load(audio_path, sr=config["sampling_rate"], mono=True)
    audio, _ = librosa.effects.trim(audio, top_db=config["trim_top_db"])

    if len(audio) < 400 or not np.isfinite(audio).all():
        raise ValueError("Audio kosong, terlalu pendek, atau rusak.")

    chunk_size = sr * config["chunk_seconds"]
    hidden_chunks = []

    for start in range(0, len(audio), chunk_size):
        chunk = audio[start:start + chunk_size]
        if len(chunk) < 400:
            continue

        inputs = w2v_processor(chunk, sampling_rate=sr, return_tensors="pt")
        input_values = inputs["input_values"].to(device)
        hidden = w2v_model(input_values=input_values).last_hidden_state[0]
        hidden_chunks.append(hidden.cpu())

    hidden_all = torch.cat(hidden_chunks, dim=0)
    features = torch.cat([
        hidden_all.mean(dim=0),
        hidden_all.std(dim=0, unbiased=False),
    ])
    return features.numpy()


# Bagian baru: fungsi ini juga bisa dipanggil dari FastAPI nanti
def predict_accent(audio_path):
    features = extract_wav2vec(audio_path)
    prediction = classifier.predict(features.reshape(1, -1))
    return str(prediction[0])


# Untuk mencoba satu file langsung dari terminal
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_path", help="Lokasi file rekaman yang ingin diprediksi")
    args = parser.parse_args()

    print("Model:", bundle["model_name"])
    print("Prediksi aksen:", predict_accent(args.audio_path))