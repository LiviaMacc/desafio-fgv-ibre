""" "Classificação de temas com TF-IDF e scikit-learn.

Treina e avalia um classificador com as notícias que têm categoria, prevê a categoria das
que vieram sem e salva as previsões em previsoes.csv.
"
from pathlib import Path

PASTA_PROJETO = Path(__file__).parent


def executar():
    print("Classificação: ainda não implementada")


if __name__ == "__main__":
    executar()
"""
import matplotlib

matplotlib.use("Agg")  # salva a figura em arquivo, sem abrir janela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from embeddings import ARQUIVO_EMBEDDINGS, montar_documentos
from exploracao import tabela
from limpeza import ARQUIVO_LIMPO, PASTA_PROJETO

PASTA_RESULTADOS = PASTA_PROJETO / "resultados"
ARQUIVO_RELATORIO = PASTA_RESULTADOS / "classificacao.txt"
ARQUIVO_MATRIZ = PASTA_RESULTADOS / "matriz_confusao.png"
ARQUIVO_PREVISOES = PASTA_PROJETO / "previsoes.csv"

# Número fixo para os sorteios da validação, para dar o mesmo resultado em toda execução
SEMENTE = 42

# Palavras muito comuns em português, que não indicam o tema (o scikit-learn só tem lista em inglês)
PALAVRAS_VAZIAS = (
    "a o as os e de do da dos das em no na nos nas um uma uns umas por para com sem que se "
    "ao aos à às pelo pela pelos pelas é são foi ser sua seu suas seus como mais mas ou "
    "entre sobre também já após até"
).split()


# TF-IDF usado em todos os modelos: tira as palavras vazias e suaviza palavras repetidas
def criar_tfidf():
    return TfidfVectorizer(stop_words=PALAVRAS_VAZIAS, sublinear_tf=True)


# Modelo escolhido: TF-IDF + Naive Bayes multinomial, o algoritmo estudado na disciplina
def criar_modelo():
    return make_pipeline(criar_tfidf(), MultinomialNB())


# Compara o modelo escolhido com o chute, com outros classificadores e com os embeddings (bônus)
def comparar_modelos(textos, vetores, rotulos):
    # 4 partes com 2 notícias de cada tema no teste, repetidas 10 vezes com sorteios diferentes
    validacao = RepeatedStratifiedKFold(n_splits=4, n_repeats=10, random_state=SEMENTE)
    candidatos = {
        "Chute (sempre o mesmo tema)": (make_pipeline(criar_tfidf(), DummyClassifier()), textos),
        "TF-IDF + Naive Bayes (escolhido)": (criar_modelo(), textos),
        "TF-IDF + Regressão Logística": (make_pipeline(criar_tfidf(), LogisticRegression(max_iter=1000)), textos),
        "TF-IDF + SVM linear": (make_pipeline(criar_tfidf(), LinearSVC()), textos),
        "Bônus: embeddings + Regressão Logística": (LogisticRegression(max_iter=1000), vetores),
        "Bônus: embeddings + SVM linear": (LinearSVC(), vetores),
    }
    linhas = []
    for nome, (modelo, entrada) in candidatos.items():
        notas = cross_validate(modelo, entrada, rotulos, cv=validacao, scoring=["f1_macro", "accuracy"])
        linhas.append({
            "modelo": nome,
            "F1 macro": f"{notas['test_f1_macro'].mean():.3f} ± {notas['test_f1_macro'].std():.3f}",
            "acurácia": f"{notas['test_accuracy'].mean():.3f}",
        })
    return pd.DataFrame(linhas)


# Previsões de validação cruzada: cada notícia é prevista por um modelo que não a viu no treino
def prever_na_validacao(textos, rotulos):
    validacao = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEMENTE)
    probabilidades = cross_val_predict(criar_modelo(), textos, rotulos, cv=validacao,
                                       method="predict_proba")
    temas = np.array(sorted(set(rotulos)))  # mesma ordem das colunas de probabilidade
    return temas[probabilidades.argmax(axis=1)], probabilidades.max(axis=1)


# Salva a matriz de confusão: linha = tema verdadeiro, coluna = tema previsto
def salvar_matriz(rotulos, previstos):
    figura, eixo = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(rotulos, previstos, ax=eixo, xticks_rotation=45,
                                            colorbar=False)
    eixo.set_xlabel("Tema previsto")
    eixo.set_ylabel("Tema verdadeiro")
    figura.tight_layout()
    figura.savefig(ARQUIVO_MATRIZ, dpi=120)
    plt.close(figura)


# Palavras que mais diferenciam cada tema dos outros, segundo o Naive Bayes treinado
def palavras_por_tema(modelo, quantidade=6):
    palavras = modelo.named_steps["tfidfvectorizer"].get_feature_names_out()
    naive_bayes = modelo.named_steps["multinomialnb"]
    log_prob = naive_bayes.feature_log_prob_  # log P(palavra | tema), uma linha por tema
    outros = (log_prob.sum(axis=0) - log_prob) / (len(log_prob) - 1)  # média dos outros temas
    linhas = []
    for i, tema in enumerate(naive_bayes.classes_):
        melhores = np.argsort(log_prob[i] - outros[i])[-quantidade:][::-1]
        linhas.append({"tema": tema, "palavras": ", ".join(palavras[melhores])})
    return pd.DataFrame(linhas)


# Função principal do módulo, chamada pelo main.py
def executar():
    df = pd.read_csv(ARQUIVO_LIMPO)
    vetores = np.load(ARQUIVO_EMBEDDINGS)  # mesma ordem das linhas de df
    textos = np.array(montar_documentos(df))  # título + texto, como nos embeddings
    tem_tema = df["categoria"].notna().to_numpy()
    rotulos = df.loc[tem_tema, "categoria"].to_numpy()
    saida = [f"Notícias com tema: {tem_tema.sum()} | sem tema (a prever): {(~tem_tema).sum()}"]

    # 1. Avaliação: média e desvio do F1 macro em 40 rodadas de validação cruzada
    saida.append("\n=== 1. Comparação de modelos (validação cruzada estratificada, 4 partes x 10 repetições)")
    saida.append(tabela(comparar_modelos(textos[tem_tema], vetores[tem_tema], rotulos)))

    # 2. Onde erra: relatório por tema, matriz de confusão e lista das notícias erradas
    previstos, confianca = prever_na_validacao(textos[tem_tema], rotulos)
    saida.append("\n=== 2. Desempenho por tema do modelo escolhido (validação cruzada, 4 partes)")
    saida.append(classification_report(rotulos, previstos, zero_division=0))
    PASTA_RESULTADOS.mkdir(exist_ok=True)
    salvar_matriz(rotulos, previstos)
    saida.append(f"Matriz de confusão salva em {ARQUIVO_MATRIZ.relative_to(PASTA_PROJETO)}")

    rotuladas = df[tem_tema].assign(previsto=previstos, confianca=confianca.round(2))
    erros = rotuladas[rotuladas["categoria"] != rotuladas["previsto"]]
    saida.append(f"\nNotícias erradas ({len(erros)} de {len(rotuladas)}):")
    saida.append(tabela(erros[["id", "categoria", "previsto", "confianca", "titulo"]]))
    acertou = rotuladas["categoria"] == rotuladas["previsto"]
    chance = 1 / len(set(rotulos))  # probabilidade de um chute entre os temas
    saida.append(f"\nConfiança média quando acerta: {rotuladas.loc[acertou, 'confianca'].mean():.2f}"
                 f" | quando erra: {rotuladas.loc[~acertou, 'confianca'].mean():.2f}"
                 f" | um chute entre {len(set(rotulos))} temas daria {chance:.2f}")

    # 3. Modelo final, treinado com todas as notícias que têm tema
    modelo = criar_modelo().fit(textos[tem_tema], rotulos)
    saida.append("\n=== 3. Palavras que mais diferenciam cada tema")
    saida.append(tabela(palavras_por_tema(modelo)))

    # 4. Previsões para as notícias sem tema, com a confiança e a opinião dos embeddings
    textos_novos = textos[~tem_tema]
    probabilidades = modelo.predict_proba(textos_novos)
    previsoes = df.loc[~tem_tema, ["id", "titulo"]].assign(
        categoria_prevista=modelo.predict(textos_novos),
        confianca=probabilidades.max(axis=1).round(2),
        embeddings_svm=LinearSVC().fit(vetores[tem_tema], rotulos).predict(vetores[~tem_tema]),
    )
    previsoes["concordam"] = np.where(previsoes["categoria_prevista"] == previsoes["embeddings_svm"],
                                      "sim", "não")
    previsoes[["id", "categoria_prevista"]].to_csv(ARQUIVO_PREVISOES, index=False, encoding="utf-8")
    saida.append("\n=== 4. Previsões para as notícias sem tema")
    saida.append("confianca: probabilidade do tema previsto pelo Naive Bayes | embeddings_svm: tema"
                 " previsto pelo melhor modelo do bônus | concordam: se os dois previram o mesmo tema")
    saida.append(tabela(previsoes[["id", "categoria_prevista", "confianca", "embeddings_svm",
                                   "concordam", "titulo"]]))
    saida.append(f"\nPrevisões salvas em {ARQUIVO_PREVISOES.relative_to(PASTA_PROJETO)}")

    texto = "\n".join(saida)
    print(texto)
    ARQUIVO_RELATORIO.write_text(texto + "\n", encoding="utf-8")
    print(f"Relatório salvo em {ARQUIVO_RELATORIO.relative_to(PASTA_PROJETO)}")


if __name__ == "__main__":
    executar()
