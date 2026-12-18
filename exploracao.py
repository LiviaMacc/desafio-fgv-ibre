"""Exploração dos dados.

Verifica se há notícias duplicadas, mostra as notícias mais curtas, verifica a frequência
de notícias por tema e quais notícias vieram sem tema. Salva uma cópia do resultado em
resultados/exploracao.txt.
"""
import pandas as pd
from limpeza import ARQUIVO_BRUTO, PASTA_PROJETO

# Constantes de caminho
PASTA_RESULTADOS = PASTA_PROJETO / "resultados"
ARQUIVO_SAIDA = PASTA_RESULTADOS / "exploracao.txt"

# Transforma o DataFrame em texto e alinha as colunas à esquerda
def tabela(dados):
    dados = dados.copy()
    formatos = {}
    for coluna in dados.columns:
        if not pd.api.types.is_numeric_dtype(dados[coluna]):  # só colunas de texto
            dados[coluna] = dados[coluna].fillna("(vazio)").astype(str)  # vazio vira texto visível
            largura = int(dados[coluna].str.len().max())  # tamanho do maior valor, como inteiro
            formatos[coluna] = lambda valor, largura=largura: f"{valor:<{largura}}"
    return dados.to_string(index=False, justify="left", formatters=formatos)

# Gera um DataFrame a partir dos dados brutos e aplica as 4 verificações
def explorar():
    df = pd.read_json(ARQUIVO_BRUTO)

    # No final, todos os elementos da lista serão unidos num arquivo .txt 
    saida = []
    saida.append(f"Total de notícias: {len(df)}")

    ## 1. Duplicadas: encontra as notícias com título repetido e as ordena pelo título
    saida.append("\n=== 1. Notícias duplicadas (com o mesmo título)")
    duplicadas = df[df["titulo"].duplicated(keep=False)].sort_values("titulo")
    if duplicadas.empty:
        saida.append("Nenhuma.")
    else:
        # Mostra só as colunas que identificam cada notícia, deixando de fora o texto que é longo
        saida.append(tabela(duplicadas[["id", "titulo", "categoria", "fonte"]]))

    ## 2. Mais curtas: calcula o tamanho de cada texto e mostra as 3 notícias com menos caracteres
    saida.append("\n=== 2. As 3 notícias mais curtas")
    
    # Cria nova coluna com o tamanho de cada texto
    tamanhos = df.assign(caracteres=df["texto"].str.len())
    mais_curtas = tamanhos.nsmallest(3, "caracteres")
    saida.append(tabela(mais_curtas[["id", "caracteres", "titulo", "categoria"]]))

    # Mediana de todas as notícias, para poder comparar
    saida.append(f"\nMediana de todas as notícias: {tamanhos['caracteres'].median():.0f} caracteres")

    ## 3. Frequência por Tema: conta quantas notícias há em cada tema
    saida.append("\n=== 3. Frequência por tema")
    saida.append(df["categoria"].value_counts().to_string())

    ## 4. Sem tema: separa as notícias com categoria vazia e mostra quantas e quais são
    saida.append("\n=== 4. Notícias sem tema")
    sem_tema = df[df["categoria"].isna()]
    saida.append(f"{len(sem_tema)} notícias:")
    saida.append(tabela(sem_tema[["id", "titulo", "fonte"]]))

    # Junta todos os elementos da lista num texto só, com uma quebra de linha entre eles
    texto = "\n".join(saida)

    # Salva o texto no arquivo .txt e mostra onde ele ficou
    PASTA_RESULTADOS.mkdir(exist_ok=True)  # cria a pasta resultados/ se ainda não existir
    ARQUIVO_SAIDA.write_text(texto + "\n", encoding="utf-8")
    print(f"\nResultado salvo em {ARQUIVO_SAIDA.relative_to(PASTA_PROJETO)}\n")


# Roda a exploração quando o arquivo é executado
if __name__ == "__main__":
    explorar()