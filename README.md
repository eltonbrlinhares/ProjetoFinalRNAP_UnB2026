# PLMAD: Detecção de Anomalias com Memória Rotulada por Patch sem Máscaras para Triagem de Fissuras em Paredes de Concreto com Poucas Imagens

Projeto Individual 2 – **Redes Neurais e Aprendizado Profundo**, UnB, 2026/2 (Prof. Díbio).
Estudante: **Elton Brasil Linhares** – Matrícula 261119458.

## Entregas

| Item | Arquivo |
|---|---|
| Relatório 1 – uso de IA (2 páginas) | [`relatorio/Relatorio1_Uso_de_IA.pdf`](relatorio/Relatorio1_Uso_de_IA.pdf) |
| Relatório 2 – artigo (modelo IEEE de conferência) | [`artigo/artigo_foundad_parede_final.pdf`](artigo/artigo_foundad_parede_final.pdf) (fonte LaTeX e figuras na mesma pasta) |

## Conteúdo do repositório

| Pasta | Conteúdo |
|---|---|
| `artigo/` | Artigo final em PDF e LaTeX, com as figuras |
| `relatorio/` | Relatório de uso de IA (PDF e Word) |
| `notebook/FoundAD_Parede_Colab.ipynb` | Caderno do Google Colab (GPU T4) que gera todos os resultados do artigo: P0 monta a divisão dos dados, P1 treina o FoundAD, P2 avalia FoundAD, memória normal e PLMAD, P3 gera os mapas de calor |
| `resultados/` | Resultados gerados pelo caderno: `tabela_parede.csv` (métricas), `ic_parede.csv` (intervalos de confiança), `escores_teste.csv` e `escores_val.csv` (escore de cada imagem), `auroc_por_foto_8img.csv`, `divisao_parede.csv` (lista de todas as imagens usadas e o conjunto de cada uma), `analise_parede.py` (gera as figuras) e `mapas_calor/` |
| `referencias/` | Links para os artigos-base: FoundAD, MRAD, AnomalyDINO, PatchCore e PIRN |

## Dados

- **Imagens:** SDNET2018, categoria W (paredes), disponível em <https://digitalcommons.usu.edu/all_datasets/48/>. As imagens exatas de cada conjunto (teste, validação, auxiliar e reserva de treino) estão em `resultados/divisao_parede.csv`.
- **Google Drive com treinos e resultados gerados:** [FoundAD_Parede_logs](https://drive.google.com/drive/folders/1Q2pdIqbY20uDss8iNd_xzkJ0vgi3bsjL).
- **Código-base do FoundAD** (cópia adaptada ao Colab, usada pelo caderno): <https://github.com/eltonbrlinhares/FoundAD>.
