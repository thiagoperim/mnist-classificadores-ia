# Classificadores no MNIST: MLP, LeNet, MiniVGGNet e MiniAlexNet

Trabalho de Inteligência Artificial, individual.
Aluno: Thiago Gonçalves Perim (matrícula 2026101761).

O trabalho compara quatro redes neurais na classificação de dígitos manuscritos do MNIST, usando TensorFlow/Keras:

- MLP: camadas densas de 256 e 128 neurônios.
- LeNet: mesma arquitetura do exemplo do professor (duas convoluções 5x5 de 20 e 50 filtros, densa de 500).
- MiniVGGNet: arquitetura do enunciado, sem BatchNormalization, com entrada 28x28x3 (o canal cinza é repetido três vezes).
- MiniAlexNet: versão reduzida da AlexNet (5 convoluções e 3 camadas densas), adaptada ao MNIST.

## Arquivos

- `src/modelos.py`: definição das quatro arquiteturas.
- `src/treinar.py`: carrega o MNIST, treina, avalia e salva os resultados.
- `treinamento_colab.ipynb`: notebook para rodar no Google Colab.
- `resultados/metricas.json`: métricas, número de parâmetros e matrizes de confusão.
- `resultados/matrizes_confusao.txt`: as quatro matrizes em texto.
- `resultados/sumarios.txt`: sumário das camadas de cada modelo.
- `requirements.txt`: dependências.

## Como executar

No Colab: abra o notebook pelo link abaixo, escolha GPU em Ambiente de execução > Alterar o tipo de ambiente de execução e use Ambiente de execução > Executar tudo.

https://colab.research.google.com/github/thiagoperim/mnist-classificadores-ia/blob/main/treinamento_colab.ipynb

Na máquina local:

```
pip install -r requirements.txt
python src/treinar.py
```

## Protocolo

- Dados: MNIST oficial, por `tf.keras.datasets.mnist.load_data()` (60 mil imagens de treino e 10 mil de teste).
- Pixels normalizados entre 0 e 1.
- Validação: as últimas 6 mil imagens do treino. O conjunto de teste só é usado na avaliação final.
- Treino: 3 épocas, batch de 256, Adam (taxa 0,001), entropia cruzada, semente 42.
- Precision, recall e F1 são média macro sobre as 10 classes.

## Resultados (Colab, GPU T4, conjunto de teste)

| Modelo | Accuracy | Precision | Recall | F1 Score | Parâmetros |
|---|---|---|---|---|---|
| MLP | 0.9710 | 0.9710 | 0.9709 | 0.9709 | 235.146 |
| LeNet | 0.9889 | 0.9889 | 0.9888 | 0.9889 | 1.256.080 |
| MiniVGGNet | 0.9920 | 0.9921 | 0.9919 | 0.9920 | 1.676.842 |
| MiniAlexNet | 0.9888 | 0.9888 | 0.9887 | 0.9887 | 395.018 |

Como a semente é fixa mas a GPU não é totalmente determinística, uma nova execução pode dar valores um pouco diferentes.

## Matrizes de confusão

Linhas: classe real. Colunas: classe prevista.

MLP

```
  969     0     1     2     1     0     5     1     1     0
    0  1121     3     1     0     2     3     0     5     0
    3     2   996     6     4     1     2     7    11     0
    0     0     4   988     0     5     0     6     6     1
    0     1     6     0   965     0     4     1     1     4
    2     0     0     9     1   865     6     1     6     2
    6     3     1     0     6     8   930     0     4     0
    1     8    10     9     3     0     0   988     1     8
    3     1     4    13     5     4     3     3   936     2
    3     6     0    15    14     4     0     7     8   952
```

LeNet

```
  975     0     0     0     0     0     2     1     2     0
    0  1129     4     0     0     0     1     1     0     0
    0     0  1030     0     0     0     0     1     1     0
    0     0     2  1003     0     2     0     0     3     0
    0     0     1     0   979     0     0     0     1     1
    1     0     0     3     0   883     1     0     3     1
    3     2     0     1     4     3   940     0     5     0
    0     3    13     1     0     1     0  1005     1     4
    1     0     3     2     0     1     0     0   964     3
    1     3     3     1     9     3     0     4     4   981
```

MiniVGGNet

```
  977     0     0     0     0     0     1     1     1     0
    0  1133     1     0     0     0     1     0     0     0
    0     0  1028     0     0     0     0     4     0     0
    0     0     1  1003     0     2     0     3     1     0
    0     0     0     0   981     0     0     0     0     1
    2     0     0     3     0   881     3     1     0     2
    4     2     0     0     1     0   951     0     0     0
    0     3     5     0     0     0     0  1019     1     0
    1     0     3     1     1     1     0     2   961     4
    2     4     1     0     8     2     0     6     0   986
```

MiniAlexNet

```
  972     0     0     0     0     0     6     1     0     1
    0  1134     0     0     0     0     0     0     1     0
    0     1  1029     0     0     0     0     1     1     0
    1     0     2   990     0     8     0     5     4     0
    0     1     0     0   976     0     3     0     1     1
    1     0     0     2     0   883     2     1     1     2
    0     3     0     0     2     1   952     0     0     0
    0     7     6     0     2     0     0  1012     1     0
    2     2     3     0     1     0     4     1   958     3
    2     2     0     0    13     2     0     6     2   982
```
