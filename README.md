# Cats vs. Dogs com Transfer Learning

**Rafael Tasinato** · Desafio de Transfer Learning da DIO

A VGG16 pré-treinada no ImageNet com a base congelada acertou **980 das 1.000 imagens de teste**. Nesse experimento, treinar todas as camadas da mesma rede pré-treinada levou quase três vezes mais tempo e gerou 16 erros adicionais.

[Executar no Colab a partir do GitHub](https://colab.research.google.com/github/Tasinato/cats-vs-dogs-transfer-learning/blob/main/CatsDogs_DIO.ipynb) · [Ler o notebook](CatsDogs_DIO.ipynb) · [Consultar as métricas em CSV](metricas.csv)

## Vale a pena treinar todas as camadas?

Os modelos B e D usam **Transfer Learning**. Ambos partem dos pesos que a VGG16 aprendeu no ImageNet. A diferença está em quais pesos o treinamento pode atualizar.

- **Feature Extraction (modelo B) — base convolucional congelada.** A VGG16 extrai características visuais, como bordas e texturas, sem alterar os pesos da base. Apenas o classificador aprende a usar essas características para distinguir gatos de cães.
- **Full Fine-Tuning (modelo D) — todas as camadas treináveis.** Desde a primeira época, o treinamento ajusta tanto os pesos da base convolucional quanto os do classificador. Assim, a rede também pode adaptar as características que extrai das imagens.

| Modelo | Acurácia | Macro-F1 | Gatos classificados como cães | Cães classificados como gatos | Treino |
|---|---:|---:|---:|---:|---:|
| A · CNN do zero | 70,80% | 70,80% | 144 | 148 | 187,7 s |
| **B · VGG16 — Feature Extraction** | **98,00%** | **98,00%** | **13** | **7** | **248,8 s** |
| C · VGG16 do zero | 53,50% | 51,85% | 325 | 140 | 292,6 s |
| D · VGG16 — Full Fine-Tuning | 96,40% | 96,40% | 23 | 13 | 718,9 s |

O macro-F1 dá o mesmo peso ao F1 de cada classe. No CSV, cão é a classe positiva. Assim, FP conta gatos classificados como cães e FN conta cães classificados como gatos.

- **B e D** partiram dos mesmos pesos do ImageNet. B treinou 32.962 parâmetros e D treinou 14.747.650. Congelar a base reduziu o tempo de treino em 65,4% nesta execução.
- **C e D** mantiveram todas as camadas treináveis. A inicialização com ImageNet aumentou o macro-F1 em 44,55 pontos percentuais. A melhor época de C foi a segunda, e o modelo errou 325 dos 500 gatos.

## Dados e avaliação

A amostra reúne 3.000 imagens do [Cats vs. Dogs da Microsoft](https://huggingface.co/datasets/microsoft/cats_vs_dogs). O notebook remove arquivos idênticos por SHA-256 e descarta rótulos conflitantes antes de sortear a amostra com a semente 42.

| Conjunto | Gatos | Cães | Total |
|---|---:|---:|---:|
| Treino | 800 | 800 | 1.600 |
| Validação | 200 | 200 | 400 |
| Teste | 500 | 500 | 1.000 |

As imagens são redimensionadas para 224 × 224 pixels com proporção preservada. O treino usa espelhamento e pequenas rotações, Adam com taxa inicial de 0,0001, lotes de 16 e dropout de 0,3. O limite é de 50 épocas. A taxa cai após três épocas sem melhora e o treino para após dez. A menor perda de validação define os pesos usados no teste.

## Como reproduzir

1. Abra o notebook pelo link do Colab acima e selecione uma GPU. A execução de referência utilizou TensorFlow 2.22.0.
2. Mantenha `INCLUIR_D = True` e execute as células em ordem. As imagens e os pesos pré-treinados vêm de fontes públicas. O código usa armazenamento temporário e dispensa credenciais pessoais.
3. Compare as curvas de aprendizagem, as matrizes de confusão e as curvas de precisão e recall. Baixe o ZIP gerado na última célula antes de encerrar a sessão. Os pesos ficam fora do ZIP.

O [CSV](metricas.csv) transcreve os valores exibidos na execução original. O notebook público preserva o código de treinamento e registra o resumo em texto. As saídas interativas e os gráficos são gerados novamente durante a execução.

## Limites da comparação

Os quatro modelos usaram a mesma divisão e uma única semente. Os tempos incluem a gravação dos pesos e dependem do hardware. A verificação por hash identifica cópias exatas, mas imagens semelhantes podem permanecer. O desempenho nesta amostra não permite prever o ganho em inspeção industrial ou em outras tarefas.

## Referências

- Simonyan e Zisserman. [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556).
- Keras. [Transfer learning and fine-tuning](https://keras.io/guides/transfer_learning/).
