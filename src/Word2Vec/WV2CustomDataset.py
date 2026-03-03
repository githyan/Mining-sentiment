import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np


def create_embedding_matrix(gensim_model):
    """
    Fungsi ini mengubah model Gensim menjadi matriks bobot PyTorch
    dan menyiapkan dictionary word2idx dengan Padding & Unknown token.
    """
    # 1. Ambil vocabulary asli
    vocab = gensim_model.wv.index_to_key
    vocab_size = len(vocab)
    vector_size = gensim_model.vector_size

    # 2. Tambahkan 2 slot khusus:
    # Index 0 = Padding (<PAD>)
    # Index 1 = Unknown (<UNK>)
    # Maka, index kata asli geser +2

    # Inisialisasi matriks dengan angka random kecil
    embedding_matrix = np.zeros((vocab_size + 2, vector_size))

    # Mapping dictionary
    word2idx = {"<PAD>": 0, "<UNK>": 1}

    # Isi matriks & dictionary
    for i, word in enumerate(vocab):
        idx = i + 2  # Geser index
        word2idx[word] = idx
        embedding_matrix[idx] = gensim_model.wv[word]

    # Ubah ke Tensor PyTorch
    embedding_weights = torch.FloatTensor(embedding_matrix)

    return embedding_weights, word2idx


class IndoSentimentDataset(Dataset):
    def __init__(self, texts, labels, word2idx, max_len=50):
        """
        Args:
            texts (list): List kalimat (string) atau list of tokens
            labels (list): List label angka (0, 1, 2)
            word2idx (dict): Dictionary mapping dari fungsi create_embedding_matrix
            max_len (int): Panjang kalimat tetap (padding/truncate)
        """
        self.texts = texts.reset_index(
            drop=True
        )  # Reset index to ensure integer-based access
        self.labels = labels
        self.word2idx = word2idx
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # 1. Ambil satu data
        text = self.texts[idx]
        label = self.labels[idx]

        # 2. Tokenisasi (Jika input masih kalimat utuh string)
        if isinstance(text, str):
            tokens = text.lower().split()
        else:
            tokens = text  # Jika sudah berupa list tokens

        # 3. Numericalization (Ubah kata jadi angka)
        # Jika kata tidak ada di word2idx, pakai index 1 (<UNK>)
        seq_indices = [self.word2idx.get(token, 1) for token in tokens]

        # 4. Padding & Truncating (Agar panjangnya sama persis = max_len)
        seq_len = len(seq_indices)

        if seq_len < self.max_len:
            # Kalau kependekan, tambah angka 0 (PAD) di belakang
            seq_indices = seq_indices + [0] * (self.max_len - seq_len)
        else:
            # Kalau kepanjangan, potong
            seq_indices = seq_indices[: self.max_len]

        # 5. Return sebagai Tensor
        return torch.LongTensor(seq_indices), torch.tensor(label, dtype=torch.long)
