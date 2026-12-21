# Desafio Técnico — Estágio em Ciência de Dados (FGV IBRE)

Solução para o desafio de busca semântica e classificação de temas em 63 notícias econômicas
fictícias. O projeto limpa os textos, gera embeddings com `sentence-transformers`, implementa uma
busca que devolve as 3 notícias mais parecidas com uma consulta e treina um classificador com
TF-IDF e `scikit-learn` para prever o tema das notícias que vieram sem categoria.

## Como rodar

Testado no Windows 11 com Python 3.11. Não usa API paga nem chave de acesso.

```bash
git clone <link deste repositório>
cd desafio-fgv-ibre
python -m venv .venv
```

Ative o ambiente (Windows: `.venv\Scripts\activate`; Linux e Mac: `source .venv/bin/activate`) e:

```bash
python -m pip install -r requirements.txt
python main.py
```

O `main.py` roda as quatro etapas em ordem, a partir de `dados/noticias_brutas.json`, e leva
menos de um minuto. Na primeira execução, o modelo de embeddings (cerca de 460 MB) é baixado da
internet e fica guardado no computador.

Cada etapa também roda sozinha (`python limpeza.py`, `python embeddings.py`, `python busca.py`,
`python classificacao.py`), desde que as anteriores já tenham gerado seus arquivos. A exploração
dos dados, que não faz parte do pipeline, roda com `python exploracao.py`.

> No Linux, o `pip` instala por padrão a versão do PyTorch com suporte a GPU, que é bem maior.
> Para instalar só a versão para CPU, rode antes
> `python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`.

## Estrutura

```
├── dados/
│   ├── noticias_brutas.json    dados originais (nunca alterados)
│   ├── noticias_limpas.csv     dados limpos (Etapa 1)
│   └── embeddings.npy          vetores das notícias (Etapa 2)
├── resultados/
│   ├── exploracao.txt          verificações feitas antes da limpeza
│   ├── busca.txt               saída das consultas (Etapa 3)
│   ├── classificacao.txt       avaliação e previsões (Etapa 4)
│   └── matriz_confusao.png     matriz de confusão do classificador
├── exploracao.py               exploração dos dados brutos
├── limpeza.py                  Etapa 1
├── embeddings.py               Etapa 2
├── busca.py                    Etapa 3
├── classificacao.py            Etapa 4
├── main.py                     roda as quatro etapas em ordem
├── previsoes.csv               previsões para as notícias sem categoria
└── requirements.txt
```

Cada etapa é um módulo com uma função `executar()`, chamada pelo `main.py`. Os módulos
reaproveitam os caminhos e as funções uns dos outros: por exemplo, a busca usa as mesmas
funções que geraram os embeddings, o que garante que a consulta e as notícias passem pelo
mesmo modelo.

## Etapa 1 — Limpeza

### O que encontrei nos dados

O arquivo tem 63 notícias, com os campos `id`, `titulo`, `texto`, `categoria`, `data` e
`fonte`. Os campos `titulo`, `data` e `fonte` vêm limpos. O problema está no `texto`, copiado do
código HTML das páginas. Os números abaixo vêm do `exploracao.py` (`resultados/exploracao.txt`)
e da leitura dos textos.

**Estrutura e temas**

- Temas equilibrados: 9 notícias de Inflação, 9 de Atividade Econômica e 8 de cada um dos outros
  quatro temas, num total de 50 com tema. Outras 13 vêm sem tema (`null`).
- Duas notícias aparecem duplicadas: ids 9 e 52 (Inflação) e ids 32 e 55 (Atividade Econômica).
  Em cada par, uma das cópias tem fonte "Replicado de ...". Os parágrafos são os mesmos; mudam só
  a linha de data e os blocos do site em volta.
- A notícia id 47 ("Nota curta", fonte "Desconhecida", sem tema) tem como texto só a palavra
  "Dólar.". É a única fora do padrão: a segunda mais curta já tem 451 caracteres, e a mediana é
  de 668.

**Sujeira no campo `texto`**

1. Tags HTML em todas as notícias (`<p>`, `<br/>`, `<span>`, `<div>`, `<strong>`, `<em>`, `<a>`).
2. Entidades HTML no lugar de acentos, em duas formas: nomeadas (`&ccedil;`) e numéricas
   (`&#231;`), às vezes na mesma notícia. Algumas notícias já trazem os acentos como letras.
3. Espaços e quebras de linha repetidos, inclusive dentro de nomes ("Banco   Central").
4. Uma linha de data ou assinatura no início de 52 notícias, em 7 formatos diferentes
   ("Publicado em: 05/08/2024 às 20h20", "Por Redação | 1 de novembro de 2024",
   "[20/03/2024 14:40]" e outros), dentro de tags diferentes ou fora de qualquer tag.
5. "Leia também:" seguido de link para outra matéria, em 34 notícias. Os títulos desses links se
   repetem e muitas vezes não têm relação com o tema: "Dólar tem semana de forte oscilação..."
   aparece em notícias de Inflação e de Mercado de Trabalho, e poderia levar o classificador e a
   busca a erros.
6. Assinatura "Fonte: ..." no final de 30 notícias, repetindo o campo `fonte`.
7. Rodapés do site em 22 notícias ("Publicidade", "Compartilhe: Facebook | X | ...", "Todos os
   direitos reservados...", "Receba as notícias no seu e-mail...").
8. Comentários HTML (`<!-- espaço de publicidade -->`) e código JavaScript de rastreamento.

Dois cuidados apareceram na leitura. Nem todo link é lixo: em 6 notícias, nomes como "Banco
Central", "IBGE" e "Caged" são links no meio da frase, e só a tag pode sair. E a linha de data só
pode ser reconhecida pelo formato do texto, não pela tag em volta.

### Decisões de tratamento

| Decisão | Por quê |
|---|---|
| BeautifulSoup para tirar o HTML | Entende tags dentro de tags, comentários e `<script>`, e converte as entidades |
| Código, comentários e rodapés (`div.rodape`) apagados pela tag | A tag identifica o bloco com segurança |
| Parágrafos que começam com "Leia também" ou "Fonte:" apagados inteiros | Tira o título da outra matéria junto com o link |
| Nos outros links, só a tag sai | "Banco Central", "IBGE" etc. continuam na frase |
| Linha de data apagada por uma expressão regular com os 7 formatos, só na primeira linha | Remove as 52 linhas de data sem tocar nas 11 notícias que começam direto no conteúdo |
| Cópias "Replicado de" removidas (ids 32 e 52), mantendo as originais | A mesma notícia no treino e no teste inflaria a avaliação, e a busca mostraria a mesma notícia duas vezes |
| Nota curta (id 47) mantida | É uma das notícias sem tema e precisa de previsão |
| Espaços repetidos e espaço antes de pontuação corrigidos; acentos padronizados (NFC) | Efeitos de tirar as tags e das duas formas de acento |
| Uma única versão do texto limpo, natural (acentos e maiúsculas) | O TF-IDF já faz a própria normalização na Etapa 4 |

O resultado fica em `dados/noticias_limpas.csv`, com as mesmas colunas do original.

### Conferência

O `limpeza.py` conta, antes e depois, em quantas notícias cada sujeira aparece:

| Sujeira | Antes (63 notícias) | Depois (61 notícias) |
|---|---|---|
| tags HTML | 63 | 0 |
| entidades HTML | 54 | 0 |
| links | 36 | 0 |
| "Leia também" | 34 | 0 |
| "Fonte:" | 30 | 0 |
| rodapés do site | 22 | 0 |
| código JavaScript | 11 | 0 |
| espaços repetidos | 63 | 0 |

Além da contagem, conferi à mão que os parágrafos apagados eram só blocos do site, que as
primeiras linhas apagadas eram todas datas e que os nomes que estavam em links continuam no
texto.

## Etapa 2 — Embeddings

Modelo escolhido: **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`**.

O vetor de cada notícia é gerado a partir de título + texto (o título resume o assunto) e
normalizado para comprimento 1. Os 61 vetores, com 384 números cada, ficam em
`dados/embeddings.npy`, na mesma ordem das linhas de `noticias_limpas.csv`.

**Por que esse modelo**

- É multilíngue, e as notícias estão em português.
- Roda bem em CPU (cerca de 5 segundos para as 61 notícias), sem GPU, API ou chave.
- O limite de 128 tokens não corta nenhuma notícia limpa: a maior tem 116 tokens. Sem a limpeza,
  o lixo de página faria os textos passarem do limite.
- Não exige prefixos nas frases, o que simplifica o código.

**Comparação com o `intfloat/multilingual-e5-small`**, modelo de mesmo tamanho treinado para
busca, nas 3 consultas do enunciado:

- consulta 1: empate, com as mesmas 3 notícias;
- consulta 2: o e5 foi melhor, porque pôs a notícia mais certa em 1º;
- consulta 3: o MiniLM foi melhor, porque achou "Real tem a maior desvalorização entre moedas
  emergentes" para "valorização do dólar", enquanto o e5 pôs em 3º a nota curta ("Dólar.");
- escala dos scores: no MiniLM, os resultados relevantes ficam bem acima da mediana do acervo;
  no e5, tudo fica entre 0,82 e 0,91, com empates nos milésimos, o que é difícil de interpretar.

São só 3 consultas, então a comparação é uma indicação, e não uma prova.

## Etapa 3 — Busca semântica

A classe `BuscaSemantica` (em `busca.py`) carrega uma vez o modelo, as notícias e os vetores.
O método `buscar(consulta, k=3)` transforma a consulta em vetor com o mesmo modelo e calcula a
similaridade de cosseno com as 61 notícias. Como todos os vetores têm comprimento 1, o cosseno é
uma multiplicação de matrizes (`vetores @ vetor_consulta`). Para dar escala aos scores, a saída
mostra também a mediana dos scores de todas as notícias. A saída completa está em
`resultados/busca.txt`.

**"déficit fiscal e endividamento do governo"** (mediana do acervo: 0,472)

| Posição | Score | id | Tema | Título |
|---|---|---|---|---|
| 1 | 0,777 | 1 | Contas Públicas | Despesa com juros da dívida pública chega a 6,2% do PIB em doze meses |
| 2 | 0,758 | 40 | Contas Públicas | Governo central tem déficit primário de R$ 18,4 bilhões em maio |
| 3 | 0,738 | 60 | (sem tema) | Dívida bruta do governo geral sobe para 78,1% do PIB |

As três falam de contas públicas, inclusive a id 60, que veio sem tema: a busca não depende do
rótulo.

**"queda da atividade industrial"** (mediana: 0,357)

| Posição | Score | id | Tema | Título |
|---|---|---|---|---|
| 1 | 0,713 | 63 | Mercado de Trabalho | Indústria fecha vagas em dois meses seguidos, mostram dados do Caged |
| 2 | 0,605 | 48 | Atividade Econômica | Produção industrial recua 0,9% em abril e interrompe sequência de altas |
| 3 | 0,564 | 41 | (sem tema) | INCC-M sobe 0,62% e custo da construção reflete reajuste da mão de obra |

As três têm a ver com indústria, mas a notícia mais certa (produção industrial) ficou em 2º: o
modelo pesou "indústria" mais do que "atividade". O 3º lugar, sobre custo da construção, é fraco.

**"valorização do dólar e impacto nas exportações"** (mediana: 0,356)

| Posição | Score | id | Tema | Título |
|---|---|---|---|---|
| 1 | 0,596 | 22 | (sem tema) | Dólar fecha acima de R$ 5,50 com aversão a risco no exterior |
| 2 | 0,551 | 6 | Setor Externo e Câmbio | Real tem a maior desvalorização entre moedas emergentes em 2024 |
| 3 | 0,545 | 38 | Setor Externo e Câmbio | Importações de bens de capital caem 5% e refletem juros elevados |

A id 6 mostra a busca semântica funcionando: o título não usa "dólar", mas o modelo entende que a
desvalorização do real é o mesmo fenômeno. O 3º fala de comércio exterior, mas de importações, e
não de exportações.

**Consulta própria: "preços mais caros para o consumidor"** (mediana: 0,380)

| Posição | Score | id | Tema | Título |
|---|---|---|---|---|
| 1 | 0,539 | 4 | (sem tema) | Vendas no varejo avançam 0,7% em julho com impulso do comércio de supermercados |
| 2 | 0,530 | 20 | Inflação | Inflação de serviços segue resistente e preocupa analistas |
| 3 | 0,523 | 56 | Inflação | IPCA de março desacelera para 0,16% com alívio nos preços de alimentos |

Escolhi essa consulta para testar se a busca entende sinônimos, já que ela não usa a palavra
"inflação". Funcionou em parte: 2 dos 3 resultados são de Inflação, e o 4º e o 5º também
seriam. O 1º, sobre vendas no varejo, fala de consumo, mas não de preços: o modelo se apoiou em
"consumidor". Os scores ficam abaixo dos das consultas do enunciado, sinal de uma ligação mais
fraca.

Testando outras consultas, apareceram duas limitações. A busca sempre devolve 3 notícias, mesmo
quando nenhuma é relevante: para "resultado do campeonato de futebol", os scores caem para 0,24
a 0,26. E a nota curta (id 47, "Dólar.") aparece no top 3 de consultas que não têm nada a ver
com ela, porque um texto de uma palavra vira um vetor genérico, parecido com muita coisa.

## Etapa 4 — Classificação de temas

### Dados e método

- 48 notícias com tema (as 50 originais menos as 2 cópias), exatamente **8 por tema**, e 13 sem
  tema, que recebem a previsão.
- Entrada: título + texto, transformados com TF-IDF. Uso uma lista própria de palavras vazias em
  português, já que o `scikit-learn` só tem lista em inglês, e `sublinear_tf=True`, para que uma
  palavra repetida não domine.
- TF-IDF e classificador ficam juntos num `Pipeline`. Assim, em cada rodada da validação, o
  vocabulário é aprendido só com as notícias de treino, sem vazamento do teste.

### Validação e métricas

Com 48 notícias, uma única divisão entre treino e teste deixaria 1 ou 2 notícias de cada tema no
teste, e o resultado dependeria muito do sorteio. Por isso usei **validação cruzada
estratificada com 4 partes, repetida 10 vezes** (40 rodadas, com sorteio fixo). Com 4 partes,
cada teste tem exatamente 2 notícias de cada tema, e repetir com sorteios diferentes estabiliza a
média.

A métrica principal é o **F1 macro**, a média do F1 dos seis temas, com cada tema pesando igual.
Mostro também a acurácia e o desvio entre as rodadas, para deixar visível a incerteza. Como
referência, incluí um classificador que sempre responde o mesmo tema (`DummyClassifier`).

### Resultados (40 rodadas)

| Modelo | F1 macro (média ± desvio) | Acurácia |
|---|---|---|
| Chute (sempre o mesmo tema) | 0,048 ± 0,000 | 0,167 |
| **TF-IDF + Naive Bayes multinomial (escolhido)** | **0,790 ± 0,118** | **0,802** |
| TF-IDF + Regressão Logística | 0,785 ± 0,117 | 0,800 |
| TF-IDF + SVM linear | 0,774 ± 0,119 | 0,792 |

Os três classificadores ficaram empatados: as diferenças entre eles são muito menores que o
desvio. Escolhi o **Naive Bayes multinomial** por ser o mais simples de explicar, por dar
probabilidades e por ser o algoritmo clássico de classificação de textos. Usei os
hiperparâmetros padrão: com tão poucos dados, ajustá-los na mesma validação daria um número
otimista.

O modelo acerta cerca de 4 em cada 5 notícias, contra 1 em 6 do chute. O desvio de ±0,12 é
grande porque cada rodada testa só 12 notícias, e cada erro muda a nota em uns 8 pontos. Como o
modelo foi escolhido olhando essa mesma validação, a média pode estar um pouco otimista; como as
diferenças entre os candidatos foram mínimas, esse efeito deve ser pequeno.

### Onde o modelo erra

Desempenho por tema, com cada notícia prevista por um modelo que não a viu no treino
(validação cruzada com 4 partes; a matriz de confusão está em `resultados/matriz_confusao.png`):

| Tema | Precisão | Recall | F1 |
|---|---|---|---|
| Atividade Econômica | 0,50 | 0,38 | 0,43 |
| Contas Públicas | 0,88 | 0,88 | 0,88 |
| Inflação | 0,73 | 1,00 | 0,84 |
| Mercado de Trabalho | 0,86 | 0,75 | 0,80 |
| Política Monetária | 0,80 | 1,00 | 0,89 |
| Setor Externo e Câmbio | 1,00 | 0,75 | 0,86 |

- **Atividade Econômica é o ponto fraco**: acerta só 3 das 8 notícias. É um tema amplo
  (indústria, PIB, confiança, investimento) que usa palavras de outros temas. A sondagem de
  confiança da indústria foi classificada como Inflação, por falar em "índice" e "expectativas",
  e o IBC-Br foi para Política Monetária, por citar "Banco Central" e "juros".
- **Alguns erros também confundiriam uma pessoa**: "Reajustes salariais superam a inflação"
  (Mercado de Trabalho) foi para Inflação, e "Real tem a maior desvalorização" (Setor Externo e
  Câmbio), que fala de juros e risco fiscal, foi para Política Monetária.
- **Inflação e Política Monetária atraem notícias de outros temas** (recall de 1,00, com precisão
  menor): palavras como "índice", "juros" e "Banco Central" puxam para eles.

As palavras que mais diferenciam cada tema, segundo o modelo treinado, fazem sentido:
Atividade Econômica (capacidade, indústria, pib), Contas Públicas (primário, déficit,
arrecadação), Inflação (preços, ipca, consumidor), Mercado de Trabalho (vagas, formais, caged),
Política Monetária (selic, copom, expectativas) e Setor Externo e Câmbio (exportações,
importações).

### Previsões e o quanto confio nelas

As previsões estão em `previsoes.csv` (colunas `id` e `categoria_prevista`); a tabela completa,
com os sinais de confiança, está em `resultados/classificacao.txt`.

A probabilidade dada pelo Naive Bayes **não serve como medida de confiança**: ficou entre 0,19 e
0,32, perto do chute (0,17 com seis temas), e quase não separa acertos (0,23 em média) de erros
(0,19) na validação. O Naive Bayes é conhecido por distribuir mal as probabilidades. Por isso usei
outro sinal: **a concordância com o melhor modelo do bônus** (embeddings + SVM linear), que olha os
textos de outro jeito.

| id | Previsão (TF-IDF + Naive Bayes) | Embeddings + SVM | Concordam | Título |
|---|---|---|---|---|
| 4 | Atividade Econômica | Inflação | não | Vendas no varejo avançam 0,7% em julho... |
| 16 | Política Monetária | Política Monetária | sim | Juros futuros sobem após fala de dirigente do Banco Central |
| 22 | Setor Externo e Câmbio | Setor Externo e Câmbio | sim | Dólar fecha acima de R$ 5,50... |
| 27 | Contas Públicas | Contas Públicas | sim | Tesouro capta R$ 31 bilhões em leilão de títulos públicos... |
| 29 | Mercado de Trabalho | Mercado de Trabalho | sim | Número de trabalhadores por aplicativo passa de 1,7 milhão... |
| 31 | Atividade Econômica | Inflação | não | Confiança do comércio cai pelo segundo mês seguido... |
| 33 | Mercado de Trabalho | Mercado de Trabalho | sim | Taxa de desocupação cai para 6,6%... |
| 37 | Política Monetária | Política Monetária | sim | Fed mantém juros nos EUA e Copom avalia impacto... |
| 41 | Inflação | Mercado de Trabalho | não | INCC-M sobe 0,62% e custo da construção reflete reajuste da mão de obra |
| 42 | Inflação | Inflação | sim | IPA agropecuário recua e reduz pressão sobre os preços ao consumidor |
| 47 | Setor Externo e Câmbio | Setor Externo e Câmbio | sim | Nota curta |
| 60 | Contas Públicas | Contas Públicas | sim | Dívida bruta do governo geral sobe para 78,1% do PIB |
| 61 | Setor Externo e Câmbio | Setor Externo e Câmbio | sim | Banco Central faz leilão de linha de US$ 2 bilhões... |

Os dois modelos concordam em **10 das 13** notícias, e nessas, quando o texto é claro, confio
bastante na previsão. Nos 3 casos de discordância, a leitura apoia o Naive Bayes: vendas no
varejo e confiança do comércio são indicadores de atividade, iguais aos rotulados como Atividade
Econômica no treino, e o INCC-M é um índice de preços, mesmo que a alta venha da mão de obra.
Ainda assim, nessas três a confiança é menor. A previsão da id 47 é plausível ("Dólar." indica
câmbio), mas se apoia numa única palavra, e por isso confio pouco nela. A id 37 (Fed e Copom)
ficou em Política Monetária, mas também tem a ver com Setor Externo.

### Bônus: outra forma de representar o texto

Treinei os mesmos tipos de classificador com os embeddings da Etapa 2 no lugar do TF-IDF, na
mesma validação:

| Modelo | F1 macro (média ± desvio) | Acurácia |
|---|---|---|
| Embeddings + Regressão Logística | 0,814 ± 0,091 | 0,835 |
| Embeddings + SVM linear | 0,851 ± 0,088 | 0,860 |

Com embeddings, os resultados foram melhores e mais estáveis. Faz sentido: o modelo de embeddings
aprendeu com milhões de textos e sabe que assuntos são parecidos mesmo com palavras diferentes,
enquanto o TF-IDF só conhece as palavras das 48 notícias de treino. As previsões oficiais
continuam com TF-IDF, como pede o enunciado; os embeddings entram como comparação e como segunda
opinião. Mesmo assim, nos 3 casos de discordância a leitura favoreceu o TF-IDF: uma média maior
não quer dizer acertar mais em todos os casos.

## Avaliação crítica

**O que funcionou**

- A limpeza removeu todos os tipos de sujeira encontrados sem perder conteúdo, e a contagem
  antes e depois comprova isso.
- A busca semântica achou notícias relevantes mesmo sem as palavras da consulta, como
  "desvalorização do real" para "valorização do dólar".
- O classificador acerta cerca de 80% das notícias com um modelo simples, e os erros têm
  explicação: concentram-se em Atividade Econômica, um tema amplo.
- Os embeddings melhoraram a classificação e serviram como segunda opinião sobre as previsões.

**O que não funcionou ou tem limites**

- Com 48 notícias para treinar, os resultados variam bastante entre as rodadas (±0,12 no F1
  macro), e o número final tem incerteza grande.
- A probabilidade do Naive Bayes não serviu para medir confiança.
- A busca sempre devolve 3 notícias, mesmo sem nenhuma relevante, e a nota curta aparece em
  consultas que não têm a ver com ela.
- A escolha do modelo de embeddings se baseou em apenas 3 consultas.

**O que eu faria com mais tempo**

- Criar um conjunto de consultas com as respostas certas marcadas para comparar modelos de
  embeddings com uma métrica, em vez de 3 consultas olhadas à mão.
- Definir um score mínimo para a busca, abaixo do qual ela avisa que não encontrou nada
  relevante, e deixar de fora da busca as notícias com texto muito curto.
- Usar a combinação de TF-IDF e embeddings no classificador e calibrar as probabilidades
  (`CalibratedClassifierCV`) para ter uma medida de confiança útil.
- Testar com mais notícias rotuladas, já que o tamanho do conjunto é o maior limite da avaliação.
