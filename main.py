"""Roda o pipeline completo do desafio, da limpeza à classificação."""
import limpeza
import embeddings
import busca
import classificacao


def main():
    limpeza.executar()
    embeddings.executar()
    busca.executar()
    classificacao.executar()


if __name__ == "__main__":
    main()