""" "Busca semântica (3 notícias mais relevantes, com score).

Transforma a consulta num vetor com o mesmo modelo dos embeddings, compara com os vetores
das notícias por similaridade de cosseno e devolve as 3 mais parecidas.
"""
import numpy as np
import pandas as pd

from embeddings import ARQUIVO_EMBEDDINGS, carregar_modelo, gerar_vetores
from exploracao import tabela
from limpeza import ARQUIVO_LIMPO, PASTA_PROJETO

PASTA_RESULTADOS = PASTA_PROJETO / "resultados"
ARQUIVO_SAIDA = PASTA_RESULTADOS / "busca.txt"

# As 3 consultas do enunciado e, por último, a consulta própria
CONSULTAS = [
    "déficit fiscal e endividamento do governo",
    "queda da atividade industrial",
    "valorização do dólar e impacto nas exportações",
    "preços mais caros para o consumidor",  # consulta própria: testa sinônimos de "inflação"
]


# Guarda o modelo, as notícias e os vetores, e devolve as notícias mais parecidas com uma consulta
class BuscaSemantica:

    # Carrega tudo uma vez só, para depois fazer quantas buscas quiser
    def __init__(self):
        self.modelo = carregar_modelo()
        self.noticias = pd.read_csv(ARQUIVO_LIMPO)
        self.vetores = np.load(ARQUIVO_EMBEDDINGS)  # mesma ordem das linhas de self.noticias

    # Score de cada notícia: como os vetores têm comprimento 1, a multiplicação já é o cosseno
    def calcular_scores(self, consulta):
        vetor_consulta = gerar_vetores(self.modelo, [consulta])[0]
        return self.vetores @ vetor_consulta

    # As k notícias de maior score, da mais parecida para a menos parecida
    def buscar(self, consulta, k=3):
        scores = self.calcular_scores(consulta)
        melhores = np.argsort(-scores)[:k]  # posições dos k maiores scores
        resultado = self.noticias.iloc[melhores][["id", "categoria", "titulo"]].copy()
        resultado["categoria"] = resultado["categoria"].fillna("(sem tema)")
        resultado.insert(0, "score", scores[melhores].round(3))
        resultado.insert(0, "posicao", range(1, k + 1))
        return resultado


# Função principal do módulo, chamada pelo main.py
def executar():
    busca = BuscaSemantica()
    saida = []
    for consulta in CONSULTAS:
        resultado = busca.buscar(consulta)
        mediana = np.median(busca.calcular_scores(consulta))
        saida.append(f'\n=== Consulta: "{consulta}"')
        saida.append(tabela(resultado))
        saida.append(f"Mediana dos scores das {len(busca.noticias)} notícias: {mediana:.3f}")

    texto = "\n".join(saida)
    print(texto)

    PASTA_RESULTADOS.mkdir(exist_ok=True)  # cria a pasta resultados/ se ainda não existir
    ARQUIVO_SAIDA.write_text(texto.lstrip("\n") + "\n", encoding="utf-8")
    print(f"\nResultado salvo em {ARQUIVO_SAIDA.relative_to(PASTA_PROJETO)}")


if __name__ == "__main__":
    executar()
