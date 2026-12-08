# Detecção de fissuras em concreto com poucas amostras normais (FoundAD)

> **Entrega final:** artigo, relatório de uso de IA e referências estão na pasta [`entrega_final/`](entrega_final/). O artigo final corresponde ao projeto das paredes ([`projeto_parede/`](projeto_parede/)), que propõe o método **PLMAD**.

Projeto Individual 2 da disciplina **Redes Neurais e Aprendizado Profundo**, UnB, 2026/2.

Este projeto aplica o **FoundAD**, apresentado na ICLR 2026 no artigo *Foundation Visual Encoders Are Secretly Few-Shot Anomaly Detectors* (Zhai et al.), à detecção de fissuras em concreto com a base **SDNET2018**. O treino usa apenas imagens **sem** fissura (1, 2, 4 ou 8 imagens), e o projeto estuda quais ajustes adaptam o modelo a esse domínio.

## Pergunta de pesquisa

Um detector de anomalias com poucas amostras, baseado em codificador de fundação e treinado só com poucas imagens de concreto sem fissura, consegue detectar fissuras? Como o número de imagens, o critério de escore e a duração do treino afetam o desempenho?

## Principais resultados

Os resultados abaixo usam 600 imagens de teste (300 com fissura e 300 sem) e a AUROC por imagem.

| Experimento | Configuração | AUROC |
|---|---|---|
| E1: linha de base | 1 imagem, 500 passos, K = 10 | 0,842 |
| E2: número de imagens | 8 imagens | 0,871 |
| E3: agregação do escore | K = 50 | 0,887 |
| E4: duração do treino | 100 passos | **0,897** |
| E5: semente | 3 sorteios com 1 imagem | 0,850 ± 0,007 |

Os ajustes mais eficazes são os mais baratos:
- **treinar menos** reduz o sobreajuste à única imagem normal;
- **agregar mais patches no escore** acompanha melhor a forma das fissuras, que são extensas ao contrário dos defeitos industriais pontuais.

Os dois ajustes superam o ganho de coletar oito vezes mais imagens.

![Experimentos de ajuste](resultados/figuras/fig_ajustes.png)

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `notebook/FoundAD_Colab.ipynb` | Caderno do Google Colab (GPU T4): treino, avaliação, mapas de calor e a **Parte E**, que roda E1 a E5 automaticamente |
| `resultados/` | `tabela_experimentos.csv` (todas as métricas), `escores_por_imagem.csv` (escore de cada imagem de teste em cada modelo), `gerar_figuras.py` e as figuras |
| `artigo/` | Artigo no modelo IEEE de conferência (`.tex` e `.pdf`) com as figuras |

## Como reproduzir

1. Abra `notebook/FoundAD_Colab.ipynb` no Google Colab, com a GPU T4 ativada.
2. Preencha a célula 1:
   - o link dos pesos do DINOv3, que a Meta envia por e-mail;
   - o caminho do dataset no formato MVTec, com uma categoria `concreto` que tenha `train/good`, `test/good` e `test/fissura`;
   - `CLASSES = concreto`.
3. Rode as células 1 a 5, o Utilitário, a B1 e a **E**. Os resultados ficam em `logs/experimentos/` e são copiados para o Google Drive.
4. Para refazer as figuras do artigo a partir dos CSVs, rode `python resultados/gerar_figuras.py`.

O código do modelo fica no fork [eltonbrlinhares/FoundAD](https://github.com/eltonbrlinhares/FoundAD), com as adaptações para o Colab e para categorias próprias. O repositório original é [ymxlzgy/FoundAD](https://github.com/ymxlzgy/FoundAD).

## Contribuição: memória de patches (FoundAD + MRAD)

Esta parte fica **separada** do projeto principal, na pasta `contribuicao_memoria/`, e não altera nenhum arquivo acima. Ela combina o FoundAD com a ideia de recuperação em memória do **MRAD** (Xu et al., ICLR 2026) e compara quatro escores sobre os mesmos codificadores DINOv3:

- **FoundAD**: erro do projetor aprendido (média dos K maiores erros de patch);
- **Memória de patches**: 1 menos a maior similaridade de cosseno com os patches das imagens normais de treino (com rotações de 90°), sem treino;
- **Fusão FoundAD + memória**: soma dos escores padronizados (z-score);
- **Fusão + memória rotulada**: soma também o escore de uma memória rotulada de imagens (com e sem fissura), consultada por atenção.

| Imagens normais | FoundAD | Memória de patches | Fusão FA + M | Fusão FA + M + R |
|---|---|---|---|---|
| 1 | 0,842 | **0,913** | 0,888 | 0,912 |
| 2 | 0,857 | **0,942** | 0,905 | 0,927 |
| 4 | 0,848 | **0,939** | 0,903 | 0,926 |
| 8 | 0,871 | **0,935** | 0,906 | 0,927 |

AUROC por imagem, K = 10, nas mesmas 600 imagens de teste. A memória supera o FoundAD em todos os cenários (diferenças pareadas de +0,065 a +0,091, todas significativas), e a fusão não ajuda: os dois escores são muito correlacionados (Spearman 0,92) e o melhor peso do FoundAD na fusão é zero.

| Pasta | Conteúdo |
|---|---|
| `contribuicao_memoria/notebook/FoundAD_Memoria_Colab.ipynb` | Caderno separado do Colab: M1 reaproveita os treinos da Parte E e M2 calcula a memória e as fusões |
| `contribuicao_memoria/resultados/` | `tabela_contribuicao.csv`, `escores_memoria.csv`, `ic_bootstrap_K10.csv`, `analise.py` e as figuras |
| `contribuicao_memoria/artigo/` | Artigo próprio da contribuição (`.tex` e `.pdf`) |

Para refazer as análises e figuras: `python contribuicao_memoria/resultados/analise.py`.

### Célula M3: diversidade na fusão

A M3 acrescenta uma **memória rotulada por patch** (pseudo-fissuras e normais difíceis extraídos, sem máscaras, de 100 + 100 imagens auxiliares rotuladas só por imagem) e uma **memória numa camada mais rasa** do DINOv3. AUROC com K = 10:

| Imagens normais | FoundAD | Memória normal | Rotulada por patch | Fusão memória + rotulada |
|---|---|---|---|---|
| 1 | 0,842 | 0,915 | **0,959** | 0,953 |
| 2 | 0,857 | 0,912 | **0,958** | 0,947 |
| 4 | 0,848 | 0,940 | 0,959 | **0,968** |
| 8 | 0,871 | 0,935 | 0,946 | **0,962** |

A memória rotulada por patch tem correlação de só 0,63 a 0,68 com o FoundAD (contra 0,87 a 0,93 da memória normal), e a fusão passa a ajudar com 4 e 8 imagens. A camada rasa quase não acrescenta informação. Resultados em `contribuicao_memoria/resultados/m3/` e artigo atualizado em `contribuicao_memoria/artigo/artigo_foundad_memoria_v2.pdf` (a primeira versão continua na mesma pasta).

## Projeto separado: paredes na proporção real

A pasta `projeto_parede/` repete o estudo **só com paredes** do SDNET2018 (W), com um teste de 4.700 imagens na proporção real (21% com fissura), divisão por foto de origem (nenhuma foto em dois conjuntos) e limiar, checkpoint e K escolhidos numa validação separada. Notebook: `projeto_parede/notebook/FoundAD_Parede_Colab.ipynb`. Resultados e análise: `projeto_parede/resultados/`. Artigo: `projeto_parede/artigo/artigo_foundad_parede.pdf` (fonte `.tex` e figuras na mesma pasta).

| Imagens normais | FoundAD | Memória normal | Rotulada por patch |
|---|---|---|---|
| 1 | 0,743 | 0,726 | **0,891** |
| 2 | 0,762 | 0,756 | **0,898** |
| 4 | 0,798 | 0,764 | **0,897** |
| 8 | 0,807 | 0,771 | **0,903** |

## Referência principal

ZHAI, G.; ZHOU, Y.; DENG, X.; HECKLER-KRAM, L.; NAVAB, N.; BUSAM, B. Foundation visual encoders are secretly few-shot anomaly detectors. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 14., 2026, Rio de Janeiro. **Proceedings** [...]. 2026.
