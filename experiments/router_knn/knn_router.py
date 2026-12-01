"""Router-KNN (Shnitzer et al., 2023, "Large Language Model Routing with Benchmark Datasets"), as a
per-query router, in the two forms that the papers describe:

  mode "label"        GraphPlanner's description: "assigns a query to the nearest neighbors in
                      embedding space and predicts the majority LLM label". Every training question gets
                      ONE label, its best LLM; a new query takes the most common label of its k neighbours.
  mode "correctness"  Shnitzer et al. (eq. 11, per-query score S1 as in their MixInstruct experiment):
                      g_m(x) = fraction of the k neighbours that model m answered correctly; take argmax_m.

Choices the papers do not specify (set by arguments, defaults below):
  * best LLM of a training question (mode "label"): among the models that answered it correctly
        tie="cheapest"  the cheapest one (lowest output price, then lowest cost on that question)
        tie="accuracy"  the one with the highest overall training accuracy
    questions that no model answered correctly get no label and are left out of the vote
  * ties in the vote / in g_m: the model with the higher overall training accuracy, then the cheaper one
  * correct = score >= threshold (0.5)
  * embedding: "csv" = the query_embedding column of the data files (the embedding GraphPlanner itself
    uses), or "mpnet" = sentence-transformers all-mpnet-base-v2 (Shnitzer et al.); cosine distance
  * k = 5 (Shnitzer et al., HELM)
"""
import re
from collections import Counter

import numpy as np
import pandas as pd

_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def parse_embedding(s):
    """'tensor([-2.9e-02, ...])' (the data files' format) -> float vector."""
    body = s[s.index("[") + 1: s.rindex("]")]
    return np.array([float(x) for x in _NUM.findall(body)], dtype=np.float32)


def embed(df, how):
    if how == "csv":
        x = np.stack([parse_embedding(s) for s in df.query_embedding])
    elif how == "mpnet":
        from sentence_transformers import SentenceTransformer
        x = SentenceTransformer("sentence-transformers/all-mpnet-base-v2").encode(
            df["query"].tolist(), batch_size=64, show_progress_bar=False)
    else:
        raise ValueError(how)
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


class KNNRouter:
    def __init__(self, train_csv, labels_csv, llm_data, k=5, mode="label", tie="cheapest",
                 embedding="csv", threshold=0.5):
        self.k, self.mode, self.embedding = k, mode, embedding
        self.llms = list(llm_data)
        train = pd.read_csv(train_csv)
        train["qidx"] = range(len(train))
        lab = pd.read_csv(labels_csv)
        lab = lab[lab.llm.isin(self.llms)]
        score = lab.pivot_table(index="qidx", columns="llm", values="score").reindex(columns=self.llms)
        cost = lab.pivot_table(index="qidx", columns="llm", values="cost").reindex(columns=self.llms)
        keep = score.dropna().index                                  # questions with every model
        score, cost = score.loc[keep], cost.loc[keep]
        y = (score.values >= threshold).astype(np.float32)          # [n, M] correctness
        self.train_acc = dict(zip(self.llms, y.mean(0)))
        self.price = {m: llm_data[m]["output_price"] for m in self.llms}
        # model preference for breaking ties: higher training accuracy, then cheaper
        self.pref = {m: (self.train_acc[m], -self.price[m]) for m in self.llms}

        if mode == "label":
            labels = []
            for i in range(len(y)):
                ok = [j for j in range(len(self.llms)) if y[i, j] > 0]
                if not ok:
                    labels.append(None)
                elif tie == "cheapest":
                    labels.append(self.llms[min(ok, key=lambda j: (self.price[self.llms[j]], cost.values[i, j]))])
                elif tie == "accuracy":
                    labels.append(self.llms[max(ok, key=lambda j: self.pref[self.llms[j]])])
                else:
                    raise ValueError(tie)
            has = np.array([lb is not None for lb in labels])
            self.labels = np.array([lb for lb in labels if lb is not None])
            rows = keep[has]
            self.y = None
        elif mode == "correctness":
            rows, self.y, self.labels = keep, y, None
        else:
            raise ValueError(mode)
        self.x = embed(train.set_index("qidx").loc[rows].reset_index(), embedding)
        self.n_train = len(rows)

    def describe(self):
        s = [f"Router-KNN: mode={self.mode}, k={self.k}, embedding={self.embedding}, "
             f"{self.n_train} training questions in the index"]
        s.append("training accuracy (direct answer): " +
                 ", ".join(f"{m} {100 * a:.1f}" for m, a in sorted(self.train_acc.items(), key=lambda t: -t[1])))
        if self.labels is not None:
            c = Counter(self.labels)
            s.append("label share: " + ", ".join(f"{m} {100 * n / len(self.labels):.1f}%" for m, n in c.most_common()))
        return "\n".join(s)

    def route(self, df):
        """df: questions (with query / query_embedding). Returns the chosen LLM for each row."""
        q = embed(df, self.embedding)
        sim = q @ self.x.T                                          # cosine similarity
        nn = np.argpartition(-sim, kth=min(self.k, sim.shape[1] - 1), axis=1)[:, :self.k]
        out = []
        for i in range(len(q)):
            if self.mode == "label":
                votes = Counter(self.labels[nn[i]])
                best = max(votes.values())
                out.append(str(max((m for m, v in votes.items() if v == best), key=lambda m: self.pref[m])))
            else:
                g = self.y[nn[i]].mean(0)                           # g_m(x) for every model
                best = g.max()
                out.append(max((m for j, m in enumerate(self.llms) if g[j] == best), key=lambda m: self.pref[m]))
        return out
