"""Vectorizaciones del libro: BoW, TF-IDF (clásicas) y Word2Vec (semántica distribucional).

Flujo completo del proyecto:
    1. python limpieza.py        -> lee libro.txt y genera texto_limpio.txt
    2. python vectorizacion.py   -> vectoriza y guarda las gráficas .png
"""

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import PCA
from gensim.models import Word2Vec
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

import matplotlib

matplotlib.use("Agg")  # guarda las figuras sin abrir ventana

ARCHIVO_LIMPIO = "texto_limpio.txt"
TAM_DOCUMENTO = 50      # tokens por "documento" (fragmento del libro)
N_PALABRAS = 60         # palabras más frecuentes a graficar
PALABRAS_CONSULTA = []  # opcional: ["amor", "guerra"] para ver vecinas en Word2Vec


# ---------------------------------------------------------
# 1. CARGA DE DATOS
# ---------------------------------------------------------
def cargar_corpus(ruta, tam=TAM_DOCUMENTO):
    """Divide el texto limpio en fragmentos que funcionan como documentos."""
    with open(ruta, "r", encoding="utf-8") as f:
        tokens = f.read().split()
    docs = [tokens[i:i + tam] for i in range(0, len(tokens), tam)]
    # descarta fragmento final corto
    docs = [d for d in docs if len(d) >= tam // 2]
    return tokens, docs


# ---------------------------------------------------------
# 2. VECTORIZACIONES
# ---------------------------------------------------------
def vectorizar_clasicas(corpus_texto):
    bow = CountVectorizer()
    x_bow = bow.fit_transform(corpus_texto)
    tfidf = TfidfVectorizer()
    x_tfidf = tfidf.fit_transform(corpus_texto)
    return (x_bow, bow.vocabulary_), (x_tfidf, tfidf.vocabulary_)


def entrenar_word2vec(docs):
    return Word2Vec(
        sentences=docs,
        vector_size=100,
        window=5,
        min_count=3,
        sg=1,          # skip-gram
        epochs=50,
        seed=42,
        workers=1,     # reproducible
    )


# ---------------------------------------------------------
# 3. GRÁFICAS 3D (PCA)
# ---------------------------------------------------------
def graficar_3d(matriz_palabras, palabras, titulo, color, salida):
    """matriz_palabras: filas = palabras, columnas = dimensiones."""
    coords = PCA(n_components=3, random_state=42).fit_transform(
        matriz_palabras)
    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
               c=color, s=60, edgecolors="k", alpha=0.8, depthshade=True)
    for (x, y, z), palabra in zip(coords, palabras):
        ax.text(x, y, z, palabra, fontsize=8)
    ax.set_title(titulo)
    ax.set_xlabel("Comp. Principal 1")
    ax.set_ylabel("Comp. Principal 2")
    ax.set_zlabel("Comp. Principal 3")
    plt.tight_layout()
    fig.savefig(salida, dpi=150)
    plt.close(fig)
    print(f"Gráfica guardada: {salida}")


def main():
    tokens, docs = cargar_corpus(ARCHIVO_LIMPIO)
    corpus_texto = [" ".join(d) for d in docs]
    print(f"Tokens: {len(tokens)} | Documentos (fragmentos): {len(docs)}")

    (x_bow, vocab_bow), (x_tfidf, vocab_tfidf) = vectorizar_clasicas(corpus_texto)
    w2v = entrenar_word2vec(docs)
    print(f"Vocabulario BoW: {len(vocab_bow)} | Word2Vec: {len(w2v.wv)}")

    # palabras frecuentes presentes en los tres espacios
    frecuentes = [p for p, _ in Counter(tokens).most_common()
                  if p in vocab_bow and p in w2v.wv][:N_PALABRAS]

    idx = [vocab_bow[p] for p in frecuentes]
    # palabras x documentos
    m_bow = x_bow.T.toarray()[idx]
    m_tfidf = x_tfidf.T.toarray()[[vocab_tfidf[p] for p in frecuentes]]
    m_w2v = np.array([w2v.wv[p] for p in frecuentes])    # palabras x 100 dims

    graficar_3d(m_bow, frecuentes, "Espacio BoW 3D (conteos)",
                "orange", "espacio_bow_3d.png")
    graficar_3d(m_tfidf, frecuentes, "Espacio TF-IDF 3D (importancia)",
                "teal", "espacio_tfidf_3d.png")
    graficar_3d(m_w2v, frecuentes, "Espacio Word2Vec 3D (semántica distribucional)",
                "crimson", "espacio_word2vec_3d.png")

    # palabras más cercanas según Word2Vec
    consulta = PALABRAS_CONSULTA or frecuentes[:5]
    print("\n--- Vecinas semánticas (Word2Vec) ---")
    for p in consulta:
        if p in w2v.wv:
            vecinas = [v for v, _ in w2v.wv.most_similar(p, topn=5)]
            print(f"{p}: {vecinas}")


if __name__ == "__main__":
    main()
