""" "Geração de embeddings com sentence-transformers.

Lê os dados limpos, transforma o texto de cada notícia num vetor numérico com um modelo
pré-treinado e salva os vetores para a busca semântica.
"""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from limpeza import ARQUIVO_LIMPO, PASTA_PROJETO

# Modelo escolhido: multilíngue, roda sem GPU e não precisa de prefixos nas frases
NOME_MODELO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# Vetores das notícias, na mesma ordem das linhas de noticias_limpas.csv
ARQUIVO_EMBEDDINGS = PASTA_PROJETO / "dados" / "embeddings.npy"


# Carrega o modelo; na primeira vez, ele é baixado da internet e fica guardado no computador
def carregar_modelo():
    return SentenceTransformer(NOME_MODELO)


# Junta título e texto de cada notícia, já que o título resume o assunto
def montar_documentos(df):
    return (df["titulo"] + ". " + df["texto"]).tolist()


# Transforma uma lista de textos em vetores de comprimento 1, prontos para o cosseno
def gerar_vetores(modelo, textos):
    return modelo.encode(textos, normalize_embeddings=True, show_progress_bar=False)


# Função principal do módulo, chamada pelo main.py
def executar():
    df = pd.read_csv(ARQUIVO_LIMPO)
    modelo = carregar_modelo()
    vetores = gerar_vetores(modelo, montar_documentos(df))
    np.save(ARQUIVO_EMBEDDINGS, vetores)

    linhas, colunas = vetores.shape
    print(f"Embeddings: {linhas} notícias, {colunas} números cada, "
          f"salvos em {ARQUIVO_EMBEDDINGS.relative_to(PASTA_PROJETO)}")


if __name__ == "__main__":
    executar()