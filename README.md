# Reconhecimento de datilologia em Libras com MLP e LSTM

Códigos, dados e resultados do trabalho de conclusão de curso sobre o reconhecimento de datilologia (alfabeto manual) em Libras a partir de landmarks de mão extraídos com o MediaPipe. São comparados um MLP e uma LSTM unidirecional, treinados com 4 participantes (A, B, C e D) em 12 *folds*, nas versões limpa e com ruído dos dados, seguidos de um pós-processamento das sequências de letras e de uma correção por LLM.

## Estrutura

| Pasta ou arquivo | Conteúdo |
|---|---|
| `dados_por_pessoa/` | Vetores extraídos e rótulos. Organização: `<limpo ou com_ruido>/<participante A a D>/<palavra>/pessoaNvideoM-XX.csv` e `.txt` |
| `mlp.py`, `lstm.py` | Treino, validação e teste do MLP e da LSTM |
| `inferencia.py` | Inferência com os melhores modelos e pós-processamento determinístico |
| `selecionar_folds.py` | Escolhe, para cada combinação, o *fold* com mais palavras exatas e gera as listas para o LLM |
| `deslocamentos_com_ruido.csv` | Deslocamento estimado entre os rótulos e os quadros de cada vídeo da versão com ruído |
| `estimar_deslocamento.py`, `aplicar_deslocamento.py` | Estimativa exploratória do deslocamento e aplicação do arquivo acima em versões anteriores de `mlp.py` e `lstm.py` (mantidos para consulta; as versões atuais de `mlp.py` e `lstm.py` já usam o arquivo) |
| `extrair_vetores_todos.py` | Extração dos vetores dos vídeos com o MediaPipe (mantido para consulta, ver abaixo) |
| `resultados_mlp/`, `resultados_lstm/` | Resultados do treinamento final (com espelhamento): métricas, gráficos, logs e modelos de cada *fold* |
| `resultados_sem_espelhamento/` | Mesma estrutura, para o treinamento sem espelhamento |
| `resultados_inferencia/` | Sequências de letras obtidas na inferência, antes e depois do pós-processamento |
| `listas_llm/` | Listas de sequências enviadas ao LLM, o prompt e, em `ChatGPT/`, as respostas |

Cada arquivo `.csv` de dados tem as colunas `frame`, `timestamp_ms` e as 63 coordenadas `x0, y0, z0, ..., x20, y20, z20` (21 pontos da mão). O arquivo `.txt` de mesmo nome tem um rótulo por quadro do vídeo original (letras de A a Z e `*` para a transição).

Os vídeos originais não estão incluídos.

## Como instalar

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Para a GPU, instale a versão do PyTorch adequada ao equipamento em https://pytorch.org.

## Como usar

Os scripts `mlp.py` e `lstm.py` têm a constante `PASTA_PROJETO`, que aponta para uma pasta do computador do autor. **Antes de rodar, altere essa linha para a pasta onde o repositório foi salvo.**

Treino e teste de um *fold* e de um tipo de dado, ou de todos:

```
python mlp.py --fold 1 --tipo limpo
python lstm.py --fold 1 --tipo com_ruido
python mlp.py --all
python lstm.py --all
```

`--all` roda os 24 treinamentos (12 *folds* x 2 tipos de dado) e salva `resultados_completos.csv` na pasta de resultados.

O espelhamento no treinamento é controlado pela constante `ESPELHAR_TREINO` (`True` no treinamento final). Para refazer a execução sem espelhamento, defina `ESPELHAR_TREINO = False` nos dois scripts.

Inferência e pós-processamento (a partir da pasta do projeto):

```
python inferencia.py
python selecionar_folds.py
```

`inferencia.py` aceita opções como `--limiar`, `--arquiteturas` e `--folds` (veja o início do arquivo).

## Observações

- A extração dos vetores (`extrair_vetores_todos.py`) usa os vídeos, que não estão neste repositório, e o modelo `hand_landmarker.task` do MediaPipe. O script foi escrito para outra estrutura de pastas e serve principalmente para consulta; os vetores já extraídos estão em `dados_por_pessoa/`.
- Na execução sem espelhamento, a versão com ruído ainda não usava o alinhamento por deslocamento (`deslocamentos_com_ruido.csv`). Por isso, só os resultados limpo→limpo dessa execução são diretamente comparáveis aos do treinamento final.
- Os treinamentos usam uma única semente (`SEED = 42`).
