import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import os

# 1. Experiment options: all dataset can be applied to each of the perceprons,
# but it's reasonable to leave in only consonants for 'voiced' and 'soft' qualities
# since all vowels have those features set to constants
# It works for 'stressed' feature too with vowels

EPOCHS = 30
BATCH_SIZE = 128
LR = 0.005

# Choosing: 'vowel', 'voiced', 'soft', 'stressed'
# Choosing: 'all', 'consonants' (для voiced/soft), 'vowels' (для stressed)
experiment_configs = {
    "vowel": "all",
    "voiced": "consonants",
    "soft": "consonants",
    "stressed": "vowels"
}

# 2. Loading the dataset
raw_data = torch.load("probing_dataset.pt", weights_only=False)


for feature, filter_mode in experiment_configs.items():
    X_list, y_list = [], []
    for item in raw_data:
        is_vowel = item["features"]["vowel"]

        # Filtering the dataset depending on the feature in focus
        # Skipping the vowels if we need the consonants
        if filter_mode == "consonants" and is_vowel == 1:
            continue
        # Skipping the consonants if we need the vowels
        if filter_mode == "vowels" and is_vowel == 0:
            continue

        X_list.append(item["embedding"])
        # Here what feature gets in as an 'Y' is determined
        y_list.append(item["features"][feature])

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)

    print(f"Признак: '{feature}' | Режим: '{filter_mode}' | Всего сэмплов: {len(X)}")
    print(
        f"Баланс классов: 1 -> {int(y.sum())} шт. ({y.mean()*100:.1f}%), 0 -> {len(y) - int(y.sum())} шт."
    )

    # 3. Division to train and test sets (со стратификацией по классам)
    # 'stratify' keeps the distribution of '1's and '0's in 'test' the same as in the 'train' set
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    # 4. Defining single-layered perceptron (96 ins -> 1 out)
    model = nn.Linear(96, 1)
    criterion = nn.BCEWithLogitsLoss()  # Loss function that incorporates sigmoid
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # 5. Train cycle
    for epoch in range(EPOCHS):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_x).squeeze(1)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

    # 6. Evaluating on a test set
    model.eval()
    with torch.no_grad():
        test_logits = model(torch.tensor(X_test)).squeeze(1)
        test_probs = torch.sigmoid(test_logits).numpy()
        test_preds = (test_probs >= 0.5).astype(int)

    acc = accuracy_score(y_test, test_preds)
    f1 = f1_score(y_test, test_preds)

    print(f"\n--- Результаты для '{feature}' ---")
    print(f"Test Accuracy: {acc * 100:.2f}%")
    print(f"Test F1-Score: {f1:.4f}")




    # creating a specific folder to store the weights
    os.makedirs("probing_weights", exist_ok=True)

    # Filename is formed by target feature and the filtration level
    save_path = f"probing_weights/probe_{feature}_{filter_mode}.pt"

    # Saving only weights (state_dict)
    torch.save(model.state_dict(), save_path)
    print(f"Веса перцептрона сохранены в: {save_path}")
    print()
