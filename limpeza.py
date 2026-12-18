"""Limpeza e tratamento de texto.

Lê dados/noticias_brutas.json, limpa o campo "texto" e salva os dados limpos.
"""

import re
import unicodedata

# Importando a classe 'Path' (transforma os caminhos das pastas em objetos)
from pathlib import Path
import pandas as pd
from bs4 import BeautifulSoup, Comment

# Guarda o nome da pasta do projeto
PASTA_PROJETO = Path(__file__).parent
# Guarda o caminho dos dados brutos
ARQUIVO_BRUTO = PASTA_PROJETO / "dados" / "noticias_brutas.json"
# Guarda o caminho dos dados limpos, gerado por esta etapa
ARQUIVO_LIMPO = PASTA_PROJETO / "dados" / "noticias_limpas.csv"

# Parágrafos que vêm do site, e não da notícia, reconhecidos pelo começo do texto
INICIOS_DO_SITE = ("Leia também", "Fonte:")

# Linha de data ou assinatura no início da notícia, nos 7 formatos vistos na exploração
LINHA_DE_DATA = re.compile(
    r"""^(
        Publicado\ em:\ \d{2}/\d{2}/\d{4}\ às\ \d{2}h\d{2}     # Publicado em: 05/08/2024 às 20h20
      | Atualizado\ em\ \d{4}-\d{2}-\d{2}\ \d{2}:\d{2}:\d{2}   # Atualizado em 2024-11-06 10:30:00
      | Por\ Redação\ \|\ \d{1,2}\ de\ [a-zç]+\ de\ \d{4}      # Por Redação | 1 de novembro de 2024
      | \d{2}/\d{2}/\d{4}\ -\ \d{2}h\d{2}\ \|\ Economia         # 16/08/2024 - 20h40 | Economia
      | \[\d{2}/\d{2}/\d{4}\ \d{2}:\d{2}\]                      # [20/03/2024 14:40]
      | \d{2}/\d{2}/\d{4}\ –\ Nota\ à\ Imprensa                 # 06/11/2024 – Nota à Imprensa
      | \d{2}/\d{2}/\d{4}                                       # 06/11/2024
    )$""",
    re.VERBOSE,
)

# Sujeiras contadas na conferência final (o certo é sobrar zero de cada uma)
SUJEIRAS = {
    "tags HTML": r"<[^>]+>",
    "entidades HTML": r"&[a-zA-Z]+;|&#\d+;",
    "links": r"https?://",
    "Leia também": r"Leia tamb",  # sem o "ém", que no texto bruto às vezes vem como entidade
    "Fonte:": r"Fonte:",
    "rodapés do site": r"Publicidade|Compartilhe:|direitos reservados|Assine a newsletter",
    "código JavaScript": r"dataLayer",
    "espaços repetidos": r"\s{2,}",
}


# Apaga do HTML os blocos que são do site: código, comentários, rodapés e parágrafos do site
def remover_blocos_do_site(sopa):
    for tag in sopa.find_all(["script", "style"]):
        tag.decompose()
    for comentario in sopa.find_all(string=lambda texto: isinstance(texto, Comment)):
        comentario.extract()
    for rodape in sopa.select("div.rodape"):
        rodape.decompose()
    # Apaga o parágrafo inteiro, e não só o link, para não deixar o título de outra matéria
    for paragrafo in sopa.find_all("p"):
        if paragrafo.get_text(strip=True).startswith(INICIOS_DO_SITE):
            paragrafo.decompose()


# Tira as tags (mantendo o texto de dentro delas, como "Banco Central") e separa em linhas
def separar_linhas(sopa):
    texto = sopa.get_text("\n")  # converte também as entidades: &ccedil; vira ç
    texto = unicodedata.normalize("NFC", texto)  # mesma forma de acento em todas as notícias
    linhas = [re.sub(r"\s+", " ", linha).strip() for linha in texto.split("\n")]
    return [linha for linha in linhas if linha]


# Apaga a primeira linha só quando ela está num dos formatos de data; as outras ficam
def remover_linha_de_data(linhas):
    if linhas and LINHA_DE_DATA.match(linhas[0]):
        return linhas[1:]
    return linhas


# Junta as linhas num texto só e tira o espaço que sobra antes da pontuação ("IBGE , o")
def juntar_linhas(linhas):
    texto = " ".join(linhas)
    texto = re.sub(r"\s+([,.;:!?)])", r"\1", texto)
    texto = re.sub(r"\(\s+", "(", texto)
    return texto


# Limpa o texto de uma notícia, aplicando as funções acima em ordem
def limpar_texto(texto_bruto):
    sopa = BeautifulSoup(texto_bruto, "html.parser")
    remover_blocos_do_site(sopa)
    linhas = separar_linhas(sopa)
    linhas = remover_linha_de_data(linhas)
    return juntar_linhas(linhas)


# Apaga a cópia "Replicado de ..." das notícias que aparecem duas vezes, mantendo a original
def remover_duplicadas(df):
    copia = df["titulo"].duplicated(keep=False) & df["fonte"].str.startswith("Replicado de")
    return df[~copia], df.loc[copia, "id"].tolist()


# Conta, em quantas notícias, cada sujeira aparece antes e depois da limpeza
def conferir(textos_brutos, textos_limpos):
    print(f"{'Sujeira':<20}{'antes':>7}{'depois':>8}")
    for nome, padrao in SUJEIRAS.items():
        antes = textos_brutos.str.contains(padrao, regex=True).sum()
        depois = textos_limpos.str.contains(padrao, regex=True).sum()
        print(f"{nome:<20}{antes:>7}{depois:>8}")
    print(f"{'textos vazios':<20}{(textos_brutos.str.strip() == '').sum():>7}"
          f"{(textos_limpos.str.strip() == '').sum():>8}")


# # Função principal do módulo que a main executa
def executar():
    df = pd.read_json(ARQUIVO_BRUTO)
    textos_brutos = df["texto"]

    df, ids_removidos = remover_duplicadas(df)
    df = df.assign(texto=df["texto"].apply(limpar_texto))

    df.to_csv(ARQUIVO_LIMPO, index=False, encoding="utf-8")

    print(f"Limpeza: {len(df)} notícias salvas em {ARQUIVO_LIMPO.relative_to(PASTA_PROJETO)}")
    print(f"Cópias duplicadas removidas: ids {ids_removidos}")
    print("\nConferência (em quantas notícias cada sujeira aparece):")
    conferir(textos_brutos, df["texto"])


if __name__ == "__main__":
    executar()