"""Limpeza e tratamento de texto.

Lê dados/noticias_brutas.json, limpa o campo "texto" e salva os dados limpos.
"""
# Importando a classe 'Path' (transforma os caminhos das pastas em objetos)
from pathlib import Path

# Guarda o nome da pasta do projeto
PASTA_PROJETO = Path(__file__).parent
# Guarda o caminho dos dados brutos
ARQUIVO_BRUTO = PASTA_PROJETO / "dados" / "noticias_brutas.json"

# Função principal do módulo que a main executa
def executar():
    print("Limpeza: ainda não implementada")


if __name__ == "__main__":
    executar()