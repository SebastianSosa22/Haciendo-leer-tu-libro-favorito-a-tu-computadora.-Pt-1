"""Limpieza de texto (normalización y lematización) de un libro en .txt con spaCy."""
import re
from collections import Counter

import pandas as pd
import spacy
from nltk.stem import SnowballStemmer

ARCHIVO_LIBRO = "libro.txt"
MODELO = "es_core_news_sm"


def cargar_modelo():
    try:
        return spacy.load(MODELO, disable=["parser", "ner"])
    except OSError:
        print("Descargando modelo...")
        from spacy.cli import download
        download(MODELO)
        return spacy.load(MODELO, disable=["parser", "ner"])


def leer_libro(ruta):
    with open(ruta, "r", encoding="utf-8") as f:
        texto = f.read()
    # Si viene de Project Gutenberg, quitamos el encabezado y pie legal
    inicio = re.search(r"\*\*\* ?START OF .*?\*\*\*", texto)
    fin = re.search(r"\*\*\* ?END OF .*?\*\*\*", texto)
    if inicio and fin:
        texto = texto[inicio.end():fin.start()]
    return texto.strip()


def main():
    nlp = cargar_modelo()
    texto = leer_libro(ARCHIVO_LIBRO)
    # los libros largos superan el límite por defecto
    nlp.max_length = len(texto) + 1000
    print(f"Texto cargado. Longitud: {len(texto)} caracteres.")

    # 1. TOKENIZACIÓN
    doc = nlp(texto)
    print(f"\n--- 1. Tokenización (total: {len(doc)}) ---")
    print([t.text for t in doc][:20])

    # 2. ELIMINACIÓN DE RUIDO (stop words y puntuación)
    relevantes, ruido = [], []
    for token in doc:
        if not token.is_stop and not token.is_punct and token.text.strip():
            relevantes.append(token.text)
        elif token.is_stop:
            ruido.append(token.text)
    print("\n--- 2. Filtrado de stop words ---")
    print(f"Eliminadas (ejemplo): {ruido[:10]}")
    print(f"Conservadas (ejemplo): {relevantes[:10]}")
    print(f"Reducción: de {len(doc)} a {len(relevantes)} tokens")

    # 3. LEMATIZACIÓN Y NORMALIZACIÓN (minúsculas)
    normalizados, cambios = [], []
    for token in doc:
        if not token.is_stop and not token.is_punct and token.text.strip():
            lema = token.lemma_.lower()
            normalizados.append(lema)
            if token.text.lower() != lema:
                cambios.append(f"{token.text} -> {lema}")
    print("\n--- 3. Lematización y normalización ---")
    print(f"Total de tokens procesados: {len(normalizados)}")
    print(f"Ejemplos de cambios: {cambios[:10]}")
    print(f"Resultado final (primeros 10): {normalizados[:10]}")

    # 4. COMPARATIVA STEMMING vs LEMATIZACIÓN
    stemmer = SnowballStemmer("spanish")
    filas = []
    for token in doc:
        if not token.is_stop and not token.is_punct and token.text.strip():
            stem = stemmer.stem(token.text)
            lema = token.lemma_.lower()
            filas.append({"Original": token.text, "Stemming": stem,
                          "Lematización": lema, "Coinciden": stem == lema})
    df = pd.DataFrame(filas).drop_duplicates(subset="Original")
    print("\n--- 4. Stemming vs Lematización (primeros 15) ---")
    print(df.head(15).to_string(index=False))

    # 5. Palabras más frecuentes y guardado del texto limpio
    print("\n--- 5. 10 lemas más frecuentes ---")
    print(Counter(normalizados).most_common(10))
    with open("texto_limpio.txt", "w", encoding="utf-8") as f:
        f.write(" ".join(normalizados))
    print("\nTexto limpio guardado en texto_limpio.txt")


if __name__ == "__main__":
    main()
