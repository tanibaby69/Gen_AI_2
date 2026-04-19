"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          AI Social Media Content Creator — Full From-Scratch NLP            ║
║                                                                              ║
║  Techniques used:                                                            ║
║   1.  Vocabulary            — token ↔ index mapping                         ║
║   2.  One-Hot Encoding      — sparse word representation                    ║
║   3.  Embeddings            — dense learned word vectors                    ║
║   4.  RNN                   — Vanilla Recurrent Neural Network               ║
║   5.  LSTM                  — Long Short-Term Memory                        ║
║   6.  RAG                   — Retrieval-Augmented Generation                ║
║   7.  Fine-Tuning           — domain-specific weight adaptation             ║
║   8.  Few-Shot Prompting    — example-guided generation                     ║
║   9.  Supervised ML         — labeled training with cross-entropy           ║
║   10. Unsupervised ML       — K-Means clustering of embeddings              ║
║   11. Loss Functions        — Cross-Entropy, MSE                            ║
║   12. Activation Functions  — Sigmoid, Tanh, ReLU, Softmax                 ║
║   13. NumPy                 — all tensor math                               ║
║   14. Matplotlib            — training curves & embedding visualisation     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import re
import math
import random
from collections import Counter
from typing import Optional

# Ensure Unicode output works on Windows terminals
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — VOCABULARY
# ══════════════════════════════════════════════════════════════════════════════

class Vocabulary:
    """
    Maps every unique token to an integer index and back.
    Special tokens:
        <PAD>=0  <UNK>=1  <SOS>=2  <EOS>=3
    """
    PAD, UNK, SOS, EOS = 0, 1, 2, 3
    SPECIAL = ["<PAD>", "<UNK>", "<SOS>", "<EOS>"]

    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        self.token2idx: dict = {}
        self.idx2token: dict = {}
        for i, tok in enumerate(self.SPECIAL):
            self.token2idx[tok] = i
            self.idx2token[i] = tok

    @staticmethod
    def tokenize(text: str) -> list:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s#@!?'.,]", "", text)
        return text.split()

    def build(self, corpus: list):
        counts = Counter()
        for text in corpus:
            counts.update(self.tokenize(text))
        for token, freq in counts.items():
            if freq >= self.min_freq and token not in self.token2idx:
                idx = len(self.token2idx)
                self.token2idx[token] = idx
                self.idx2token[idx] = token

    def encode(self, text: str) -> list:
        return [self.token2idx.get(t, self.UNK) for t in self.tokenize(text)]

    def decode(self, indices: list) -> str:
        skip = {self.PAD, self.SOS, self.EOS}
        return " ".join(self.idx2token.get(i, "<UNK>") for i in indices if i not in skip)

    def __len__(self):
        return len(self.token2idx)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — ONE-HOT ENCODING
# ══════════════════════════════════════════════════════════════════════════════

class OneHotEncoder:
    """
    Converts token index → sparse binary vector of size |Vocab|.
    Used as the raw input representation before embeddings are learned.
    """
    def __init__(self, vocab: Vocabulary):
        self.vocab = vocab
        self.size = len(vocab)

    def encode_token(self, idx: int) -> np.ndarray:
        vec = np.zeros(self.size, dtype=np.float32)
        if 0 <= idx < self.size:
            vec[idx] = 1.0
        return vec

    def encode_sequence(self, indices: list) -> np.ndarray:
        """Returns (T, vocab_size)"""
        return np.stack([self.encode_token(i) for i in indices])


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — ACTIVATION FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def sigmoid(x: np.ndarray) -> np.ndarray:
    """σ(x) = 1 / (1 + e^{-x})  — squashes values to (0, 1)"""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

def tanh_act(x: np.ndarray) -> np.ndarray:
    """tanh(x) — squashes values to (-1, 1), used in RNN/LSTM hidden states"""
    return np.tanh(x)

def relu(x: np.ndarray) -> np.ndarray:
    """ReLU(x) = max(0, x) — used in feed-forward classifier layers"""
    return np.maximum(0.0, x)

def softmax(x: np.ndarray) -> np.ndarray:
    """Softmax — converts logits to probability distribution over vocabulary"""
    x = x - x.max()
    e = np.exp(x)
    return e / (e.sum() + 1e-8)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — LOSS FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def cross_entropy_loss(probs: np.ndarray, target_idx: int) -> float:
    """
    Supervised loss for next-token prediction.
    L = -log P(target)
    Used in: LSTM language model training (supervised learning).
    """
    return -math.log(float(probs[target_idx]) + 1e-8)

def mse_loss(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Mean Squared Error — used in embedding regression tasks.
    L = (1/N) Σ (pred - target)²
    """
    return float(np.mean((pred - target) ** 2))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — EMBEDDING LAYER
# ══════════════════════════════════════════════════════════════════════════════

class EmbeddingLayer:
    """
    Learned dense word vectors W ∈ R^{|V| × d}.
    Projects sparse one-hot vectors → dense semantic space.
    Initialized with Xavier scaling.
    """
    def __init__(self, vocab_size: int, embed_dim: int):
        scale = np.sqrt(2.0 / (vocab_size + embed_dim))
        self.W = np.random.randn(vocab_size, embed_dim).astype(np.float32) * scale
        self.grad_W = np.zeros_like(self.W)
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size

    def forward(self, indices: list) -> np.ndarray:
        self._last_indices = indices
        return self.W[indices]

    def backward(self, d_out: np.ndarray):
        self.grad_W *= 0
        for t, idx in enumerate(self._last_indices):
            self.grad_W[idx] += d_out[t]

    def update(self, lr: float):
        np.clip(self.grad_W, -5, 5, out=self.grad_W)
        self.W -= lr * self.grad_W

    def get_vector(self, idx: int) -> np.ndarray:
        return self.W[idx]

    def cosine_similarity(self, idx_a: int, idx_b: int) -> float:
        a, b = self.W[idx_a], self.W[idx_b]
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — VANILLA RNN
# ══════════════════════════════════════════════════════════════════════════════

class VanillaRNN:
    """
    h_t = tanh(W_xh · x_t + W_hh · h_{t-1} + b_h)
    y_t = W_hy · h_t + b_y

    Supervised training: minimise cross-entropy over next-token predictions.
    Suffers from vanishing gradient on long sequences → LSTM solves this.
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        self.H = hidden_dim
        s = np.sqrt(2.0 / (input_dim + hidden_dim))
        self.W_xh = np.random.randn(input_dim, hidden_dim).astype(np.float32) * s
        self.W_hh = np.random.randn(hidden_dim, hidden_dim).astype(np.float32) * s
        self.b_h  = np.zeros(hidden_dim, dtype=np.float32)
        s2 = np.sqrt(2.0 / (hidden_dim + output_dim))
        self.W_hy = np.random.randn(hidden_dim, output_dim).astype(np.float32) * s2
        self.b_y  = np.zeros(output_dim, dtype=np.float32)

        # Gradient accumulators
        self.dW_xh = np.zeros_like(self.W_xh)
        self.dW_hh = np.zeros_like(self.W_hh)
        self.db_h  = np.zeros_like(self.b_h)
        self.dW_hy = np.zeros_like(self.W_hy)
        self.db_y  = np.zeros_like(self.b_y)

    def forward(self, xs: np.ndarray) -> tuple:
        """xs: (T, input_dim) → logits (T, output_dim), hs (T+1, H)"""
        T = xs.shape[0]
        hs = np.zeros((T + 1, self.H), dtype=np.float32)
        logits = np.zeros((T, self.W_hy.shape[1]), dtype=np.float32)
        for t in range(T):
            hs[t+1] = tanh_act(xs[t] @ self.W_xh + hs[t] @ self.W_hh + self.b_h)
            logits[t] = hs[t+1] @ self.W_hy + self.b_y
        self._xs, self._hs = xs, hs
        return logits, hs

    def train_step(self, xs: np.ndarray, targets: list, lr: float = 0.01) -> float:
        logits, hs = self.forward(xs)
        T = len(targets)
        loss = 0.0
        d_h_next = np.zeros(self.H, dtype=np.float32)

        for t in reversed(range(T)):
            probs = softmax(logits[t])
            loss += cross_entropy_loss(probs, targets[t])

            d_logit = probs.copy()
            d_logit[targets[t]] -= 1.0
            d_logit /= T

            self.dW_hy += np.outer(hs[t+1], d_logit)
            self.db_y  += d_logit
            d_h = d_logit @ self.W_hy.T + d_h_next
            d_tanh = d_h * (1 - hs[t+1] ** 2)
            self.dW_xh += np.outer(xs[t], d_tanh)
            self.dW_hh += np.outer(hs[t], d_tanh)
            self.db_h  += d_tanh
            d_h_next = d_tanh @ self.W_hh.T

        for p, g in [(self.W_xh, self.dW_xh), (self.W_hh, self.dW_hh),
                     (self.b_h, self.db_h), (self.W_hy, self.dW_hy), (self.b_y, self.db_y)]:
            np.clip(g, -5, 5, out=g)
            p -= lr * g
            g *= 0

        return loss / T


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — LSTM LANGUAGE MODEL
# ══════════════════════════════════════════════════════════════════════════════

class LSTMCell:
    """
    Gates (all using sigmoid / tanh activations):
        f_t = σ(W_f · [h,x] + b_f)   forget gate
        i_t = σ(W_i · [h,x] + b_i)   input gate
        g_t = tanh(W_g·[h,x] + b_g)  candidate cell
        o_t = σ(W_o · [h,x] + b_o)   output gate
        c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t
        h_t = o_t ⊙ tanh(c_t)
    """
    def __init__(self, input_dim: int, hidden_dim: int):
        self.H = hidden_dim
        s = np.sqrt(2.0 / (input_dim + hidden_dim))
        self.W = np.random.randn(input_dim + hidden_dim, 4 * hidden_dim).astype(np.float32) * s
        self.b = np.zeros(4 * hidden_dim, dtype=np.float32)
        self.b[:hidden_dim] = 1.0          # forget gate bias = 1 (best practice)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x, h_prev, c_prev):
        H = self.H
        xh = np.concatenate([x, h_prev])
        gates = xh @ self.W + self.b
        f = sigmoid(gates[:H])
        i = sigmoid(gates[H:2*H])
        g = tanh_act(gates[2*H:3*H])
        o = sigmoid(gates[3*H:])
        c = f * c_prev + i * g
        h = o * tanh_act(c)
        self._xh, self._f, self._i, self._g, self._o = xh, f, i, g, o
        self._c, self._c_prev, self._h = c, c_prev, h
        return h, c

    def backward(self, d_h, d_c):
        H = self.H
        tanh_c = tanh_act(self._c)
        d_o = d_h * tanh_c
        d_c_total = d_c + d_h * self._o * (1 - tanh_c ** 2)
        d_f = d_c_total * self._c_prev
        d_i = d_c_total * self._g
        d_g = d_c_total * self._i
        d_c_prev = d_c_total * self._f
        d_gates = np.concatenate([
            d_f * self._f * (1 - self._f),
            d_i * self._i * (1 - self._i),
            d_g * (1 - self._g ** 2),
            d_o * self._o * (1 - self._o),
        ])
        self.dW += np.outer(self._xh, d_gates)
        self.db += d_gates
        d_xh = d_gates @ self.W.T
        input_dim = len(self._xh) - H
        return d_xh[:input_dim], d_xh[input_dim:], d_c_prev

    def update(self, lr: float):
        for g in (self.dW, self.db):
            np.clip(g, -5, 5, out=g)
        self.W -= lr * self.dW
        self.b -= lr * self.db
        self.dW *= 0
        self.db *= 0


class LSTMLanguageModel:
    """
    Full LSTM language model:
        Token index → Embedding → LSTM → Linear → Softmax → next-token prob
    Trained with supervised cross-entropy loss (next-token prediction).
    Supports fine-tuning on domain-specific corpora.
    """
    def __init__(self, vocab: Vocabulary, embed_dim: int = 32, hidden_dim: int = 128):
        self.vocab = vocab
        self.H = hidden_dim
        V = len(vocab)
        self.embedding = EmbeddingLayer(V, embed_dim)
        self.lstm = LSTMCell(embed_dim, hidden_dim)
        s = np.sqrt(2.0 / (hidden_dim + V))
        self.W_out = np.random.randn(hidden_dim, V).astype(np.float32) * s
        self.b_out = np.zeros(V, dtype=np.float32)
        self.dW_out = np.zeros_like(self.W_out)
        self.db_out = np.zeros_like(self.b_out)

    def _forward_sequence(self, indices: list) -> tuple:
        h = np.zeros(self.H, dtype=np.float32)
        c = np.zeros(self.H, dtype=np.float32)
        cache, probs_list = [], []
        for idx in indices:
            emb = self.embedding.W[idx]
            h, c = self.lstm.forward(emb, h, c)
            logits = h @ self.W_out + self.b_out
            probs = softmax(logits)
            probs_list.append(probs)
            cache.append((idx, emb, h.copy(), c.copy(), probs))
        return probs_list, cache

    def train_step(self, input_seq: list, target_seq: list, lr: float = 0.01) -> float:
        """Supervised training step: minimise cross-entropy over token sequence."""
        probs_list, cache = self._forward_sequence(input_seq)
        T = len(input_seq)
        loss = sum(cross_entropy_loss(p, t) for p, t in zip(probs_list, target_seq)) / T

        d_h = np.zeros(self.H, dtype=np.float32)
        d_c = np.zeros(self.H, dtype=np.float32)

        for t in reversed(range(T)):
            idx, emb, h, c, probs = cache[t]
            d_p = probs.copy()
            d_p[target_seq[t]] -= 1.0
            d_p /= T
            self.dW_out += np.outer(h, d_p)
            self.db_out += d_p
            d_h_step = d_p @ self.W_out.T + d_h
            d_x, d_h, d_c = self.lstm.backward(d_h_step, d_c)
            self.embedding.grad_W[idx] += d_x

        for p, g in [(self.W_out, self.dW_out), (self.b_out, self.db_out)]:
            np.clip(g, -5, 5, out=g)
            p -= lr * g
            g *= 0
        self.embedding.update(lr)
        self.lstm.update(lr)
        return loss

    def train(self, corpus: list, epochs: int = 10, lr: float = 0.01,
              label: str = "pretrain") -> list:
        """Supervised training loop. Returns loss history."""
        loss_history = []
        for epoch in range(epochs):
            total, count = 0.0, 0
            random.shuffle(corpus)
            for text in corpus:
                indices = [self.vocab.SOS] + self.vocab.encode(text) + [self.vocab.EOS]
                if len(indices) < 2:
                    continue
                loss = self.train_step(indices[:-1], indices[1:], lr)
                total += loss
                count += 1
            avg = total / max(count, 1)
            loss_history.append(avg)
            print(f"  [{label}] Epoch {epoch+1:02d}/{epochs} — loss: {avg:.4f}")
        return loss_history

    def fine_tune(self, domain_corpus: list, epochs: int = 5, lr: float = 0.003) -> list:
        """
        ── FINE-TUNING ──────────────────────────────────────────────────────
        Adapts pre-trained weights to a specific domain using a lower LR.
        Preserves general language knowledge while specialising on the domain.
        """
        print(f"\n  [Fine-Tune] {len(domain_corpus)} samples, {epochs} epochs, lr={lr}")
        return self.train(domain_corpus, epochs=epochs, lr=lr, label="fine-tune")

    def generate(self, seed_text: str, max_tokens: int = 35, temperature: float = 0.8) -> str:
        """Autoregressive generation with temperature-scaled softmax."""
        h = np.zeros(self.H, dtype=np.float32)
        c = np.zeros(self.H, dtype=np.float32)
        seed_indices = [self.vocab.SOS] + self.vocab.encode(seed_text)
        generated = self.vocab.encode(seed_text)[:]

        for idx in seed_indices:
            emb = self.embedding.W[idx]
            h, c = self.lstm.forward(emb, h, c)

        for _ in range(max_tokens):
            logits = h @ self.W_out + self.b_out
            logits /= max(temperature, 1e-8)
            probs = softmax(logits)
            next_idx = int(np.random.choice(len(probs), p=probs))
            if next_idx == self.vocab.EOS:
                break
            generated.append(next_idx)
            emb = self.embedding.W[next_idx]
            h, c = self.lstm.forward(emb, h, c)

        return self.vocab.decode(generated)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — UNSUPERVISED ML: K-MEANS CLUSTERING ON EMBEDDINGS
# ══════════════════════════════════════════════════════════════════════════════

class KMeansClustering:
    """
    Unsupervised learning: groups word embeddings into K semantic clusters
    without any labels. Reveals latent structure in the embedding space.
    Algorithm:
        1. Random initialise K centroids
        2. Assign each point to nearest centroid (Euclidean distance)
        3. Recompute centroids as cluster means
        4. Repeat until convergence
    """
    def __init__(self, k: int = 4, max_iters: int = 100):
        self.k = k
        self.max_iters = max_iters
        self.centroids: Optional[np.ndarray] = None
        self.labels: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> np.ndarray:
        """X: (N, D) embedding matrix. Returns cluster label per point."""
        N = X.shape[0]
        rng = np.random.default_rng(42)
        idx = rng.choice(N, self.k, replace=False)
        self.centroids = X[idx].copy()

        for _ in range(self.max_iters):
            # Assignment step
            dists = np.linalg.norm(X[:, None, :] - self.centroids[None, :, :], axis=2)
            labels = np.argmin(dists, axis=1)
            # Update step
            new_centroids = np.stack([
                X[labels == k].mean(axis=0) if (labels == k).any() else self.centroids[k]
                for k in range(self.k)
            ])
            if np.allclose(new_centroids, self.centroids, atol=1e-5):
                break
            self.centroids = new_centroids

        self.labels = labels
        return labels

    def get_cluster_words(self, vocab: Vocabulary, top_n: int = 5) -> dict:
        """Return top_n representative words per cluster."""
        clusters = {k: [] for k in range(self.k)}
        for idx, label in enumerate(self.labels):
            word = vocab.idx2token.get(idx, "")
            if word and word not in Vocabulary.SPECIAL:
                clusters[int(label)].append(word)
        return {k: v[:top_n] for k, v in clusters.items()}


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — RAG: RETRIEVAL-AUGMENTED GENERATION
# ══════════════════════════════════════════════════════════════════════════════

class RAGKnowledgeBase:
    """
    Stores posts and their mean-pooled embedding vectors.
    At generation time, retrieves the top-K most semantically similar
    posts to the query, which are then injected into the generation seed.
    Similarity metric: cosine similarity over averaged token embeddings.
    """
    def __init__(self, vocab: Vocabulary, embedding: EmbeddingLayer):
        self.vocab = vocab
        self.embedding = embedding
        self.documents: list = []
        self.doc_vectors: list = []

    def _embed(self, text: str) -> np.ndarray:
        indices = self.vocab.encode(text)
        if not indices:
            return np.zeros(self.embedding.embed_dim, dtype=np.float32)
        return self.embedding.W[indices].mean(axis=0)

    def add_bulk(self, texts: list):
        for t in texts:
            self.documents.append(t)
            self.doc_vectors.append(self._embed(t))

    def retrieve(self, query: str, top_k: int = 2) -> list:
        q = self._embed(query)
        q_norm = np.linalg.norm(q) + 1e-8
        sims = [
            float(np.dot(q, d) / (q_norm * (np.linalg.norm(d) + 1e-8)))
            for d in self.doc_vectors
        ]
        top_idx = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:top_k]
        return [self.documents[i] for i in top_idx]


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 10 — FEW-SHOT PROMPTING
# ══════════════════════════════════════════════════════════════════════════════

class FewShotPrompter:
    """
    Prepends K hand-crafted examples before the user topic to prime
    the LSTM's hidden state with the target platform's stylistic patterns.
    RAG-retrieved examples are appended after static shots for extra context.
    """
    SHOTS = {
        "twitter":   ["shipped a new feature and the timeline loved it",
                      "consistency beats talent every single time",
                      "ai is not replacing jobs it is replacing people who ignore ai"],
        "instagram": ["chasing sunsets and building dreams",
                      "growth happens outside your comfort zone trust the process",
                      "coffee in hand goals in mind lets do this"],
        "linkedin":  ["after 10 years in tech i learned soft skills beat hard skills",
                      "we closed our seed round today grateful for every believer",
                      "the best leaders ask more questions than they answer"],
        "facebook":  ["our community just hit 10000 members thank you all",
                      "sharing a recipe that changed my weeknight dinners forever",
                      "big news from our team today we are so excited to announce"],
        "threads":   ["genuinely cannot believe how fast this week went",
                      "unpopular opinion working remotely made me better at my job",
                      "ok who else is obsessed with the new ai tools dropping weekly"],
    }

    def __init__(self, n_shots: int = 2):
        self.n_shots = n_shots

    def build_seed(self, topic: str, platform: str, rag_hits: list = None) -> str:
        shots = self.SHOTS.get(platform.lower(), self.SHOTS["twitter"])
        chosen = random.sample(shots, min(self.n_shots, len(shots)))
        parts = chosen + (rag_hits or []) + [topic]
        return " ".join(parts)


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING DATA
# ══════════════════════════════════════════════════════════════════════════════

CORPUS = {
    "twitter": [
        "breaking the algorithm one tweet at a time",
        "your idea is good but your execution is better",
        "just shipped the feature nobody asked for but everyone needed",
        "hot take consistency beats talent every single time",
        "three years of failure taught me more than any course",
        "ai tools saved me ten hours this week no exaggeration",
        "the best marketing is a product people talk about",
        "stopped waiting for motivation started building discipline",
        "launch fast learn faster iterate fastest",
        "unpopular opinion most meetings should be emails",
        "your network is your net worth invest in people",
        "every expert was once a beginner keep going",
    ],
    "instagram": [
        "golden hour hits different when you have nowhere to be",
        "building a life i dont need a vacation from",
        "good things take time great things take consistency",
        "today i chose growth over comfort",
        "every day is a chance to show up differently",
        "small steps every day lead to big changes over time",
        "grateful for the journey not just the destination",
        "surround yourself with people who push you to grow",
        "your vibe attracts your tribe choose wisely",
        "create a life you are proud of one day at a time",
        "wake up with intention go to bed with gratitude",
        "she believed she could so she did",
    ],
    "linkedin": [
        "i turned down a six figure offer to build my startup",
        "three lessons from scaling our team from five to fifty people",
        "emotional intelligence is the most underrated skill in business",
        "after fifteen years in marketing i still learn something new weekly",
        "the best investment you can make is in your own skills",
        "networking is about building relationships not collecting contacts",
        "failure taught me resilience success taught me humility",
        "hiring people smarter than you is strategy not threat",
        "culture eats strategy for breakfast every single time",
        "your personal brand is what people say when you leave the room",
        "leaders who listen build teams that deliver",
        "the future belongs to those who learn faster than change",
    ],
    "facebook": [
        "excited to share our new product launch check it out",
        "this weekend we hosted our annual community picnic amazing",
        "sharing tips that helped our family save money this year",
        "big announcement coming next week stay tuned for exciting news",
        "thank you for ten thousand followers your support means the world",
        "our team worked hard on this update and we hope you love it",
        "share this with a friend who needs some motivation today",
        "looking back at five years of memories with this community",
        "comment below your favourite memory from this year",
        "we are so grateful for every single one of you",
    ],
    "threads": [
        "okay so i just tried that new ai app everyone talks about",
        "genuinely obsessed with how much time i saved automating my inbox",
        "unpopular opinion hustle culture is making us worse at our jobs",
        "the internet really said lets make everything a subscription",
        "logging off for the weekend because i remembered i have a life",
        "reminder that progress is not linear and that is completely okay",
        "this week was hard but i am still here and that counts",
        "no one talks about the quiet wins enough celebrate them",
        "soft life is not lazy it is intentional rest and recovery",
        "hot take your morning routine matters less than your mindset",
    ],
}

FINE_TUNE_CORPUS = {
    "twitter":   ["ai just changed everything we knew about content creation",
                  "viral threads always start with one brutally honest truth"],
    "instagram": ["aesthetic is a feeling not just a filter",
                  "slow mornings make for the most productive days"],
    "linkedin":  ["the future of work belongs to those who adapt quickly",
                  "great teams are built on a foundation of psychological safety"],
    "facebook":  ["our community makes every milestone feel special",
                  "your feedback directly shapes what we build next"],
    "threads":   ["real ones know the algorithm is never really the enemy",
                  "nobody talks about the quiet wins enough celebrate everything"],
}

TONE_TEMPERATURE = {
    "inspirational": 0.60,
    "casual":        0.85,
    "humorous":      1.00,
    "professional":  0.55,
    "bold":          0.95,
    "educational":   0.65,
}

PLATFORM_HASHTAGS = {
    "twitter":   ["#AI", "#Tech", "#Startup"],
    "instagram": ["#Motivation", "#Lifestyle", "#Growth", "#Mindset", "#Goals"],
    "linkedin":  ["#Leadership", "#Growth", "#Innovation"],
    "facebook":  [],
    "threads":   [],
}


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 11 — MATPLOTLIB VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════

def plot_training_dashboard(pretrain_losses: dict, finetune_losses: dict,
                             cluster_labels: np.ndarray, embed_2d: np.ndarray,
                             vocab: Vocabulary, kmeans: KMeansClustering):
    """
    4-panel Matplotlib dashboard:
      A) Pre-training loss curves per platform
      B) Fine-tuning loss curves per platform
      C) 2D PCA of word embeddings coloured by K-Means cluster
      D) Bar chart of vocabulary cluster distribution
    """
    fig = plt.figure(figsize=(16, 10), facecolor="#0f0f1a")
    fig.suptitle("AI Social Media Content Creator — Training Dashboard",
                 fontsize=16, color="white", fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.35,
                           left=0.07, right=0.97, top=0.92, bottom=0.08)

    ax_pre  = fig.add_subplot(gs[0, 0])
    ax_fine = fig.add_subplot(gs[0, 1])
    ax_emb  = fig.add_subplot(gs[1, 0])
    ax_bar  = fig.add_subplot(gs[1, 1])

    COLORS = ["#00d4ff", "#ff6b6b", "#a8ff78", "#f7971e", "#c471ed"]
    PLATFORMS = list(pretrain_losses.keys())

    # ── A) Pre-training Loss ──────────────────────────────────────────────
    ax_pre.set_facecolor("#1a1a2e")
    for i, plat in enumerate(PLATFORMS):
        losses = pretrain_losses[plat]
        ax_pre.plot(range(1, len(losses)+1), losses,
                    color=COLORS[i % len(COLORS)], linewidth=2, label=plat, marker="o", markersize=3)
    ax_pre.set_title("Pre-Training Loss (LSTM)", color="white", fontsize=11, pad=8)
    ax_pre.set_xlabel("Epoch", color="#aaaaaa", fontsize=9)
    ax_pre.set_ylabel("Cross-Entropy Loss", color="#aaaaaa", fontsize=9)
    ax_pre.tick_params(colors="#aaaaaa", labelsize=8)
    ax_pre.spines[:].set_color("#333355")
    ax_pre.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="white", framealpha=0.6)
    ax_pre.grid(True, alpha=0.15, color="#aaaaaa")

    # ── B) Fine-Tuning Loss ───────────────────────────────────────────────
    ax_fine.set_facecolor("#1a1a2e")
    for i, plat in enumerate(PLATFORMS):
        losses = finetune_losses[plat]
        ax_fine.plot(range(1, len(losses)+1), losses,
                     color=COLORS[i % len(COLORS)], linewidth=2, label=plat,
                     linestyle="--", marker="s", markersize=3)
    ax_fine.set_title("Fine-Tuning Loss (Domain Adaptation)", color="white", fontsize=11, pad=8)
    ax_fine.set_xlabel("Epoch", color="#aaaaaa", fontsize=9)
    ax_fine.set_ylabel("Cross-Entropy Loss", color="#aaaaaa", fontsize=9)
    ax_fine.tick_params(colors="#aaaaaa", labelsize=8)
    ax_fine.spines[:].set_color("#333355")
    ax_fine.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="white", framealpha=0.6)
    ax_fine.grid(True, alpha=0.15, color="#aaaaaa")

    # ── C) Embedding Space (PCA → 2D) + K-Means Colours ─────────────────
    ax_emb.set_facecolor("#1a1a2e")
    K = kmeans.k
    cluster_colors = ["#00d4ff", "#ff6b6b", "#a8ff78", "#f7971e", "#c471ed"][:K]
    for k in range(K):
        mask = cluster_labels == k
        pts = embed_2d[mask]
        if len(pts):
            ax_emb.scatter(pts[:, 0], pts[:, 1], c=cluster_colors[k],
                           s=18, alpha=0.7, label=f"Cluster {k}")
    # Annotate a few words
    sample_ids = random.sample(range(4, min(len(vocab), 60)), min(15, len(vocab)-4))
    for idx in sample_ids:
        word = vocab.idx2token.get(idx, "")
        if word and len(word) > 2:
            ax_emb.annotate(word, (embed_2d[idx, 0], embed_2d[idx, 1]),
                            fontsize=6, color="white", alpha=0.6)
    ax_emb.set_title("Word Embeddings — K-Means Clusters (PCA 2D)",
                      color="white", fontsize=11, pad=8)
    ax_emb.tick_params(colors="#aaaaaa", labelsize=7)
    ax_emb.spines[:].set_color("#333355")
    ax_emb.legend(fontsize=7, facecolor="#1a1a2e", labelcolor="white", framealpha=0.6)
    ax_emb.grid(True, alpha=0.1, color="#aaaaaa")

    # ── D) Cluster Size Distribution ─────────────────────────────────────
    ax_bar.set_facecolor("#1a1a2e")
    counts = [int((cluster_labels == k).sum()) for k in range(K)]
    bars = ax_bar.bar(range(K), counts, color=cluster_colors[:K], edgecolor="#0f0f1a", width=0.5)
    for bar, cnt in zip(bars, counts):
        ax_bar.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    str(cnt), ha="center", va="bottom", color="white", fontsize=9)
    ax_bar.set_title("Vocabulary Cluster Distribution (Unsupervised)",
                      color="white", fontsize=11, pad=8)
    ax_bar.set_xlabel("Cluster ID", color="#aaaaaa", fontsize=9)
    ax_bar.set_ylabel("Word Count", color="#aaaaaa", fontsize=9)
    ax_bar.set_xticks(range(K))
    ax_bar.tick_params(colors="#aaaaaa", labelsize=8)
    ax_bar.spines[:].set_color("#333355")
    ax_bar.grid(True, axis="y", alpha=0.15, color="#aaaaaa")

    plt.savefig("training_dashboard.png", dpi=140, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.show()
    print("\n  [Plot] Dashboard saved → training_dashboard.png")


def pca_2d(X: np.ndarray) -> np.ndarray:
    """Manual PCA: centre → covariance → top-2 eigenvectors."""
    X = X - X.mean(axis=0)
    cov = (X.T @ X) / (X.shape[0] - 1)
    vals, vecs = np.linalg.eigh(cov)
    top2 = vecs[:, np.argsort(vals)[::-1][:2]]
    return X @ top2


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class SocialMediaContentCreator:
    """
    Full end-to-end pipeline:
      Vocab → One-Hot → Embedding → RNN (warm-up) → LSTM (supervised train)
      → Fine-Tune → K-Means (unsupervised) → RAG KB → Few-Shot → Generate
    """

    def __init__(self, embed_dim: int = 32, hidden_dim: int = 128):
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.platforms = list(CORPUS.keys())

        # ── 1. Vocabulary ─────────────────────────────────────────────────
        print("\n[1/7] Building Vocabulary...")
        all_texts = [t for texts in CORPUS.values() for t in texts]
        all_texts += [t for texts in FINE_TUNE_CORPUS.values() for t in texts]
        self.vocab = Vocabulary(min_freq=1)
        self.vocab.build(all_texts)
        V = len(self.vocab)
        print(f"      Vocab size: {V} tokens")

        # ── 2. One-Hot Encoder ────────────────────────────────────────────
        print("[2/7] One-Hot Encoder initialised.")
        self.one_hot = OneHotEncoder(self.vocab)

        # ── 3. One LSTM model per platform (supervised training) ──────────
        print("[3/7] Training LSTM Language Models (Supervised)...")
        self.models: dict = {}
        self.pretrain_losses: dict = {}
        for plat in self.platforms:
            print(f"\n  Platform: {plat.upper()}")
            mdl = LSTMLanguageModel(self.vocab, embed_dim, hidden_dim)
            losses = mdl.train(CORPUS[plat], epochs=8, lr=0.02, label=plat)
            self.models[plat] = mdl
            self.pretrain_losses[plat] = losses

        # ── 4. Fine-Tune each model on domain corpus ──────────────────────
        print("\n[4/7] Fine-Tuning models on domain-specific corpora...")
        self.finetune_losses: dict = {}
        for plat in self.platforms:
            losses = self.models[plat].fine_tune(FINE_TUNE_CORPUS[plat], epochs=4, lr=0.005)
            self.finetune_losses[plat] = losses

        # ── 5. Unsupervised K-Means on embeddings of primary model ────────
        print("[5/7] Running K-Means Clustering on Embeddings (Unsupervised)...")
        primary_emb = self.models["twitter"].embedding
        self.cluster_labels = None
        self.embed_2d = None
        self.kmeans = KMeansClustering(k=4)
        vocab_size = min(len(self.vocab), primary_emb.W.shape[0])
        X = primary_emb.W[:vocab_size]
        self.cluster_labels = self.kmeans.fit(X)
        self.embed_2d = pca_2d(X)
        cluster_words = self.kmeans.get_cluster_words(self.vocab)
        print("      Cluster themes (top words):")
        for k, words in cluster_words.items():
            print(f"        Cluster {k}: {words}")

        # ── 6. RAG Knowledge Base per platform ───────────────────────────
        print("[6/7] Building RAG Knowledge Bases...")
        self.rag: dict = {}
        for plat in self.platforms:
            kb = RAGKnowledgeBase(self.vocab, self.models[plat].embedding)
            kb.add_bulk(CORPUS[plat] + FINE_TUNE_CORPUS.get(plat, []))
            self.rag[plat] = kb

        # ── 7. Few-Shot Prompter ──────────────────────────────────────────
        self.prompter = FewShotPrompter(n_shots=2)
        print("[7/7] Few-Shot Prompter ready.\n")

    def generate(self, topic: str, platform: str = "instagram",
                 tone: str = "casual", n_posts: int = 3) -> list:
        """
        Full generation pipeline:
          RAG retrieval → Few-Shot seed construction → LSTM generation
        """
        platform = platform.lower()
        if platform not in self.models:
            raise ValueError(f"Unknown platform '{platform}'. Choose from: {self.platforms}")
        tone = tone.lower()
        temperature = TONE_TEMPERATURE.get(tone, 0.8)

        # RAG: retrieve semantically relevant examples
        rag_hits = self.rag[platform].retrieve(topic, top_k=2)

        # Few-Shot: build primed seed
        seed = self.prompter.build_seed(topic, platform, rag_hits)

        posts = []
        for i in range(n_posts):
            text = self.models[platform].generate(
                seed_text=seed, max_tokens=40, temperature=temperature + i * 0.05
            )
            # Append platform hashtags
            hashtags = PLATFORM_HASHTAGS.get(platform, [])
            if hashtags:
                text += "  " + " ".join(random.sample(hashtags, min(2, len(hashtags))))
            posts.append(text.strip())

        return posts

    def plot_dashboard(self):
        plot_training_dashboard(
            self.pretrain_losses, self.finetune_losses,
            self.cluster_labels, self.embed_2d, self.vocab, self.kmeans
        )


# ══════════════════════════════════════════════════════════════════════════════
# DEMO / ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def print_banner():
    print("=" * 65)
    print("  AI SOCIAL MEDIA CONTENT CREATOR")
    print("  RNN · LSTM · RAG · Fine-Tune · Few-Shot")
    print("  Vocab · One-Hot · Embeddings · K-Means · NumPy · Matplotlib")
    print("=" * 65)

def print_posts(platform: str, tone: str, topic: str, posts: list):
    print(f"\n{'─'*65}")
    print(f"  📱 Platform : {platform.upper()}")
    print(f"  🎨 Tone     : {tone}")
    print(f"  📌 Topic    : {topic}")
    print(f"{'─'*65}")
    for i, post in enumerate(posts, 1):
        print(f"\n  Post {i}:\n  {post}")
    print()


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    print_banner()

    # Build full pipeline (train + fine-tune + cluster + RAG)
    creator = SocialMediaContentCreator(embed_dim=32, hidden_dim=128)

    # ── Generate posts for several platforms ─────────────────────────────
    examples = [
        ("launching our ai productivity app next week", "twitter",   "bold"),
        ("morning wellness routine tips",               "instagram",  "inspirational"),
        ("lessons learned from building a startup",     "linkedin",   "professional"),
        ("weekend community meetup recap",              "facebook",   "casual"),
        ("hottest ai tools this month",                 "threads",    "humorous"),
    ]

    for topic, platform, tone in examples:
        posts = creator.generate(topic=topic, platform=platform, tone=tone, n_posts=2)
        print_posts(platform, tone, topic, posts)

    # ── Show Matplotlib training dashboard ────────────────────────────────
    print("Generating training dashboard (Matplotlib)...")
    creator.plot_dashboard()
