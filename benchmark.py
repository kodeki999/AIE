import asyncio
import time
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from torch_model import NeuralNetwork
from main import finalize, load_dataset
from db_vector_utils import query2vect, client


# ==========================================
# CONFIGURAZIONE
# ==========================================

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.pt"
DATASET_PATH = BASE_DIR / "dataset_.csv"
COLLECTION_NAME = "HSE_COS"

device = (
    torch.accelerator.current_accelerator()
    or torch.device("cpu")
)

# ==========================================
# CARICAMENTO MODELLO
# ==========================================

def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    dna = checkpoint["dna"]

    label_to_id = checkpoint["label_to_id"]
    id_to_label = {v: k for k, v in label_to_id.items()}

    X1, y1, _ = load_dataset(BASE_DIR / "dataset_2.pt")
    X2, y2, _ = load_dataset(BASE_DIR / "dataset.pt")

    x = torch.cat((X1, X2), dim=0).float()
    y = torch.cat((y1, y2), dim=0).long()

    m = NeuralNetwork()

    finalize(m, x, y, dna)

    m.to(device)
    m.load_state_dict(checkpoint["model_state_dict"])
    m.eval()

    print(f"Modello caricato su: {device}")
    print(f"Dimensione embedding: {x.shape[1]}")
    print(f"Classi: {label_to_id}")

    return m, id_to_label

# ==========================================
# PREDIZIONE RETE NEURALE
# ==========================================

def predict_phrase(m, emb, id_to_label):

    x = torch.as_tensor(
        emb,
        dtype=torch.float32,
        device=device
    ).reshape(1, -1)

    with torch.inference_mode():

        logits = m(x)
        probabilities = torch.softmax(logits, dim=1)
        confidence, predicted = probabilities.max(dim=1)

    return (
        id_to_label[predicted.item()],
        confidence.item()
    )


# ==========================================
# MATRICE DI CONFUSIONE
# ==========================================

def save_confusion_matrix(y_true, y_pred, labels, name):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )

    disp.plot(cmap="Blues", xticks_rotation=45)

    plt.title(name)
    plt.savefig(
        f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# BENCHMARK
# ==========================================

async def benchmark():

    m, id_to_label = load_model()

    classes = [
        id_to_label[i] for i in sorted(id_to_label)
    ]

    data = pd.read_csv(
    DATASET_PATH,
    sep=";",
    encoding="utf-8-sig",
    usecols=["frase", "classe"]
)

    data = data.dropna(subset=["frase", "classe"])

    data["classe"] = data["classe"].str.strip().str.lower()

    data = data.drop_duplicates(subset=["frase"])

    phrases = data["frase"].tolist()
    labels = data["classe"].tolist()

    if not phrases:
        raise ValueError("Dataset di test vuoto")

    predictions_db = []
    predictions_nn = []

    times_db = []
    times_nn = []
    times_emb = []

    results = []

    # Warm-up dei due sistemi
    vector = await query2vect(phrases[0])

    for _ in range(10):
        predict_phrase(m, vector, id_to_label)

    await client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=1
    )

    print(f"\nCampioni da verificare: {len(phrases)}")

    for index, (phrase, label) in enumerate(
        zip(phrases, labels), start=1
    ):

        # EMBEDDING
        start = time.perf_counter()

        vector = await query2vect(phrase)

        emb_time = time.perf_counter() - start

        # QDRANT
        start = time.perf_counter()

        response = await client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector,
            limit=1
        )

        if response.points:
            label_db = response.points[0].payload["tipo"]
        else:
            label_db = "NON_CLASSIFICATO"

        db_time = time.perf_counter() - start

        # RETE NEURALE
        start = time.perf_counter()

        label_nn, confidence = predict_phrase(
            m, vector, id_to_label
        )

        nn_time = time.perf_counter() - start

        predictions_db.append(label_db)
        predictions_nn.append(label_nn)

        times_db.append(db_time)
        times_nn.append(nn_time)
        times_emb.append(emb_time)

        results.append({
            "frase": phrase,
            "classe_reale": label,
            "classe_qdrant": label_db,
            "classe_neural_network": label_nn,
            "confidence_nn": confidence,
            "qdrant_corretto": label == label_db,
            "nn_corretto": label == label_nn,
            "embedding_ms": emb_time * 1000,
            "qdrant_ms": db_time * 1000,
            "neural_network_ms": nn_time * 1000
        })

        print(
            f"[{index}/{len(phrases)}] "
            f"Qdrant: {db_time * 1000:.2f} ms | "
            f"NN: {nn_time * 1000:.2f} ms"
        )

    # ======================================
    # REPORT
    # ======================================

    report = []

    report.append("========== QDRANT ==========")

    report.append(classification_report(
        labels,
        predictions_db,
        labels=classes,
        zero_division=0
    ))

    report.append("========== NEURAL NETWORK ==========")

    report.append(classification_report(
        labels,
        predictions_nn,
        labels=classes,
        zero_division=0
    ))

    report.append("========== CONFRONTO FINALE ==========")

    acc_db = accuracy_score(labels, predictions_db)
    acc_nn = accuracy_score(labels, predictions_nn)

    f1_db = f1_score(
        labels, predictions_db,
        labels=classes,
        average="macro",
        zero_division=0
    )

    f1_nn = f1_score(
        labels, predictions_nn,
        labels=classes,
        average="macro",
        zero_division=0
    )

    report.append(f"Campioni: {len(phrases)}")
    report.append(f"Accuracy Qdrant: {acc_db:.2%}")
    report.append(f"Accuracy NN: {acc_nn:.2%}")

    report.append(f"Macro F1 Qdrant: {f1_db:.4f}")
    report.append(f"Macro F1 NN: {f1_nn:.4f}")

    report.append(
        f"Embedding medio: {np.mean(times_emb)*1000:.3f} ms"
    )

    report.append(
        f"Qdrant medio: {np.mean(times_db)*1000:.3f} ms"
    )

    report.append(
        f"NN medio: {np.mean(times_nn)*1000:.3f} ms"
    )

    report.append(
        f"Qdrant P95: {np.percentile(times_db, 95)*1000:.3f} ms"
    )

    report.append(
        f"NN P95: {np.percentile(times_nn, 95)*1000:.3f} ms"
    )

    report.append(
        f"Speedup NN: {np.mean(times_db)/np.mean(times_nn):.2f}x"
    )

    report_text = "\n".join(report)

    print(report_text)

    # Salvataggio report
    with open("benchmark_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    # Salvataggio risultati delle singole frasi
    pd.DataFrame(results).to_csv(
        "benchmark_results.csv",
        index=False
    )

    # Matrici di confusione
    matrix_classes = list(dict.fromkeys(
        classes + labels + predictions_db + predictions_nn
    ))

    save_confusion_matrix(
        labels,
        predictions_db,
        matrix_classes,
        "confusion_matrix_qdrant"
    )

    save_confusion_matrix(
        labels,
        predictions_nn,
        matrix_classes,
        "confusion_matrix_nn"
    )


# ==========================================
# AVVIO SCRIPT
# ==========================================

if __name__ == "__main__":
    asyncio.run(benchmark())
