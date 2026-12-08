# ================================================================
# LSTM UNIDIRECIONAL PARA RECONHECIMENTO DE DATILOLOGIA
# ================================================================
# O que este script faz, em uma frase:
#   treina uma LSTM que lê, quadro a quadro, as 63 coordenadas da mão extraídas
#   pelo MediaPipe e prevê a classe de CADA quadro (A-Z ou '*' = transição),
#   repetindo o processo em 12 "folds" separados por pessoa.
#
# Fluxo geral (uma execução = um fold + um tipo de dado):
#   1. Lê os CSVs (coordenadas) e os TXTs (rótulos) das pessoas do fold.
#   2. Alinha cada linha do CSV ao seu rótulo (ver "ALINHAMENTO").
#   3. Treina a LSTM nos vídeos das 2 pessoas de TREINO, usando a pessoa de
#      VALIDAÇÃO para decidir quando parar e qual versão do modelo guardar.
#   4. Carrega o melhor modelo e o testa na pessoa de TESTE, nas duas versões
#      dos dados (limpo e com_ruido).
#   5. Salva CSVs de métricas, gráficos, logs e o checkpoint do modelo.
#
# Como rodar (no terminal):
#   python lstm.py --fold 1 --tipo limpo     (um fold, um tipo)
#   python lstm.py --all                     (os 24 treinamentos)
#

import argparse
import random
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

# ============================================================
# CONFIGURAÇÕES
# ============================================================

# Caminhos das pastas. O prefixo r"..." (raw string) evita que as barras
# invertidas do Windows sejam interpretadas como caracteres especiais.
# Estrutura esperada dos dados:
#   dados_por_pessoa/<tipo>/<pessoa>/.../video.csv  e  video.txt
# onde <tipo> é "limpo" ou "com_ruido" e <pessoa> é A, B, C ou D.
# Tudo que o script gera vai para a pasta resultados_lstm/.
PASTA_PROJETO = Path(r"C:\Users\luis\Documents\TG\Trabalho Final")
PASTA_DADOS = PASTA_PROJETO / "dados_por_pessoa"
ARQUIVO_DESLOCAMENTOS = PASTA_PROJETO / "deslocamentos_com_ruido.csv"
PASTA_RESULTADOS = PASTA_PROJETO / "resultados_lstm"
PASTA_MODELOS = PASTA_RESULTADOS / "modelos"
PASTA_GRAFICOS = PASTA_RESULTADOS / "graficos"
PASTA_LOGS = PASTA_RESULTADOS / "logs"
PASTA_METRICAS = PASTA_RESULTADOS / "metricas"

# Arquitetura da rede:
#   INPUT_SIZE  = nº de características por quadro (21 pontos x 3 coordenadas).
#   HIDDEN_SIZE = nº de unidades da LSTM, isto é, o tamanho do "estado oculto" h_t
#                 (o vetor de memória de curto prazo que a LSTM carrega de um
#                 quadro para o outro).
#   NUM_LAYERS  = nº de camadas LSTM empilhadas (aqui, só 1).
#   NUM_CLASSES = 26 letras + a classe '*' de transição = 27.
INPUT_SIZE = 63
HIDDEN_SIZE = 128
NUM_LAYERS = 1
NUM_CLASSES = 27

# Hiperparâmetros de treinamento:
#   BATCH_SIZE    = quantos VÍDEOS entram juntos em cada passo de otimização
#                   (na LSTM cada elemento do lote é um vídeo inteiro).
#   MAX_EPOCHS    = limite de épocas (uma época = uma passada por todo o treino).
#   PATIENCE      = nº de épocas seguidas sem melhora na perda de validação
#                   para ativar a parada antecipada (early stopping).
#   LEARNING_RATE = tamanho do passo do otimizador Adam.
#   SEED          = semente aleatória, para que os resultados sejam repetíveis.
#   IGNORE_INDEX  = valor (-100) usado como "rótulo" nas posições de preenchimento
#                   (padding); a função de perda ignora essas posições.
BATCH_SIZE = 8  # vídeos por batch
MAX_EPOCHS = 5000
PATIENCE = 300
LEARNING_RATE = 0.001
SEED = 42
ESPELHAR_TREINO = True  # espelha x em ~50% das amostras no treino (não na validação/teste)
IGNORE_INDEX = -100  # label dos frames de preenchimento (padding)

# As duas versões do conjunto de dados e o nº de folds. O treinamento acontece
# em UMA versão por vez; o teste final acontece nas DUAS.
TIPOS_DADOS = ["limpo", "com_ruido"]
NUM_FOLDS = 12

# Cada fold: pessoas de treino, validação e teste.
# Define, para cada fold, quem treina, quem valida e quem testa.
# Ex.: fold 1 treina com A e B, valida com C e testa com D.
# Cada pessoa aparece como teste em 3 folds (D: 1-3, C: 4-6, B: 7-9, A: 10-12).
FOLDS = {
    1: {"treino": ["A", "B"], "validacao": "C", "teste": "D"},
    2: {"treino": ["A", "C"], "validacao": "B", "teste": "D"},
    3: {"treino": ["B", "C"], "validacao": "A", "teste": "D"},
    4: {"treino": ["A", "B"], "validacao": "D", "teste": "C"},
    5: {"treino": ["A", "D"], "validacao": "B", "teste": "C"},
    6: {"treino": ["B", "D"], "validacao": "A", "teste": "C"},
    7: {"treino": ["A", "C"], "validacao": "D", "teste": "B"},
    8: {"treino": ["A", "D"], "validacao": "C", "teste": "B"},
    9: {"treino": ["C", "D"], "validacao": "A", "teste": "B"},
    10: {"treino": ["B", "C"], "validacao": "D", "teste": "A"},
    11: {"treino": ["B", "D"], "validacao": "C", "teste": "A"},
    12: {"treino": ["C", "D"], "validacao": "B", "teste": "A"},
}


# ============================================================
# UTILIDADES
# ============================================================

# UTILIDADES
# Tee: objeto que imita um arquivo, mas repassa tudo o que recebe para VÁRIOS
# destinos. Usado para que o print() apareça no terminal E seja gravado no log.
class Tee:
    """Escreve em vários arquivos/streams ao mesmo tempo."""

    def __init__(self, *arquivos):
        self.arquivos = arquivos

    def write(self, texto):
        for arquivo in self.arquivos:
            arquivo.write(texto)
            arquivo.flush()

    def flush(self):
        for arquivo in self.arquivos:
            arquivo.flush()


# Imprime um texto entre duas linhas de '=' para separar as seções do log.
def titulo(texto, largura=80):
    print("\n" + "=" * largura)
    print(texto)
    print("=" * largura)


# Fixa as sementes de todos os geradores de números aleatórios (Python, NumPy e
# PyTorch, inclusive na GPU). Isso torna repetíveis a inicialização dos pesos e
# a ordem de embaralhamento dos dados.
def configurar_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


# Conversão entre rótulo e número da classe:
#   'A' -> 0, 'B' -> 1, ..., 'Z' -> 25, '*' -> 26.
# (ord('A') é o código numérico do caractere 'A'; subtrair dá a posição.)
def classe_para_numero(classe):
    return 26 if classe == "*" else ord(classe) - ord("A")


def numero_para_classe(numero):
    return "*" if numero == 26 else chr(ord("A") + numero)


# Um rótulo é válido se for '*' ou uma única letra maiúscula de A a Z.
# Qualquer outra coisa (vazio, minúscula, acento, etc.) é tratada como inválida
# e o quadro correspondente é descartado.
def label_valido(label):
    return label == "*" or (len(label) == 1 and "A" <= label <= "Z")


# ============================================================
# ALINHAMENTO CSV <-> TXT
# ============================================================

# ALINHAMENTO CSV <-> TXT
# O problema: o TXT tem um rótulo por quadro do vídeo original, mas o CSV só tem
# as linhas dos quadros em que o MediaPipe DETECTOU a mão. Então a linha i do CSV
# não corresponde necessariamente ao rótulo i. A coluna 'frame' do CSV diz de
# qual quadro cada linha veio, e é ela que usamos para achar o rótulo.
#
# Esta função testa UM modo de indexação e devolve a lista de associações
# (índice_no_csv, índice_no_txt, rótulo) que deram certo.
def testar_alinhamento(frames, labels, primeiro_frame, modo):
    """Associa cada linha do CSV a um label, segundo o modo de indexação."""
    # Modo "absoluto": o rótulo do quadro N está na posição N do TXT (deslocamento 0).
    # Modo "relativo": o TXT começa no primeiro quadro presente no CSV, então o rótulo
    # do quadro N está na posição N - primeiro_frame.
    deslocamento = 0 if modo == "absoluto" else primeiro_frame
    associacoes = []

    for indice_csv, frame in enumerate(frames):
        indice_label = frame - deslocamento
        # Só vale se a posição existe no TXT E o rótulo ali é válido (A-Z ou '*').
        if 0 <= indice_label < len(labels) and label_valido(labels[indice_label]):
            associacoes.append((indice_csv, indice_label, labels[indice_label]))

    return associacoes


# Testa os dois modos e escolhe o que associou MAIS quadros. Se houver empate,
# fica com o absoluto. Devolve também as contagens, usadas nos diagnósticos.
DESLOCAMENTOS = None  # carregado sob demanda


def obter_deslocamentos():
    """Dicionário {"D/Amanda/pessoa4video1-01": deslocamento} dos vídeos confiáveis.

    deslocamento = quadro do CSV que corresponde ao label de índice 0 do TXT.
    """
    global DESLOCAMENTOS
    if DESLOCAMENTOS is None:
        df = pd.read_csv(ARQUIVO_DESLOCAMENTOS)
        df = df[df["confiavel"] == "sim"]
        DESLOCAMENTOS = dict(zip(df["arquivo"], df["deslocamento"].astype(int)))
    return DESLOCAMENTOS


def alinhar_csv_txt(frames, labels, deslocamento=None):
    if not frames:
        return {
            "modo": "nenhum",
            "associacoes": [],
            "validos_absoluto": 0,
            "validos_relativo": 0,
            "primeiro_frame": None,
        }

    # Número do primeiro quadro que aparece no CSV (usado pelo modo relativo).
    primeiro_frame = min(frames)

    if deslocamento is not None:
        # índice do label = frame - deslocamento (estimado por vídeo)
        associacoes = []
        for indice_csv, frame in enumerate(frames):
            indice_label = frame - deslocamento
            if 0 <= indice_label < len(labels) and label_valido(labels[indice_label]):
                associacoes.append((indice_csv, indice_label, labels[indice_label]))
        return {
            "modo": "deslocamento",
            "associacoes": associacoes,
            "validos_absoluto": 0,
            "validos_relativo": 0,
            "primeiro_frame": primeiro_frame,
        }

    absoluto = testar_alinhamento(frames, labels, primeiro_frame, "absoluto")
    relativo = testar_alinhamento(frames, labels, primeiro_frame, "relativo")

    # O relativo só vence se for ESTRITAMENTE melhor; empate fica com o absoluto.
    if len(relativo) > len(absoluto):
        modo, associacoes = "relativo", relativo
    else:
        modo, associacoes = "absoluto", absoluto

    return {
        "modo": modo,
        "associacoes": associacoes,
        "validos_absoluto": len(absoluto),
        "validos_relativo": len(relativo),
        "primeiro_frame": primeiro_frame,
    }


# ============================================================
# CARREGAMENTO
# ============================================================

# CARREGAMENTO
# Lê um CSV de coordenadas e valida: precisa ter as colunas 'frame' e
# 'timestamp_ms', exatamente 63 colunas de coordenadas e nenhum NaN.
# Devolve (lista de números de quadro, matriz [nº_de_quadros x 63]).
def ler_csv(arquivo_csv):
    """Retorna (frames, coordenadas) validando colunas, tamanho e NaN."""
    df = pd.read_csv(arquivo_csv)

    if "frame" not in df.columns or "timestamp_ms" not in df.columns:
        raise ValueError(f"{arquivo_csv.name}: faltam frame/timestamp_ms")

    # Remove 'frame' e 'timestamp_ms': essas colunas só dizem onde o quadro estava
    # no vídeo e NÃO são características de entrada. O que sobra são as 63 coordenadas,
    # convertidas para float32 (precisão usada pelo PyTorch).
    coordenadas = df.drop(columns=["frame", "timestamp_ms"]).to_numpy(dtype=np.float32)

    if coordenadas.shape[1] != INPUT_SIZE:
        raise ValueError(
            f"{arquivo_csv.name}: esperadas {INPUT_SIZE} features, "
            f"encontradas {coordenadas.shape[1]}"
        )

    if np.isnan(coordenadas).any():
        raise ValueError(f"{arquivo_csv.name}: existem NaN")

    return df["frame"].astype(int).tolist(), coordenadas


# Lê o TXT de rótulos, no formato "A, A, *, B, ..." (colchetes opcionais), e
# devolve uma lista de strings, uma por quadro do vídeo original.
def ler_labels(arquivo_txt):
    conteudo = arquivo_txt.read_text(encoding="utf-8").strip().strip("[]")
    return [item.strip() for item in conteudo.split(",") if item.strip()]


# Carrega UM vídeo: lê CSV e TXT, alinha os dois e devolve
#   ((X, y, nome), diagnóstico)
# onde X é [nº_de_quadros x 63] (coordenadas), y é a classe de cada quadro e
# 'diagnóstico' é um dicionário com estatísticas do alinhamento (vai para um CSV).
# Retorna None se nenhum quadro do vídeo tiver rótulo válido.
def carregar_video(arquivo_csv, arquivo_txt, tipo_dados, pessoa):
    """Carrega um vídeo como (X, y, nome) mais o diagnóstico.

    Retorna None se nenhum frame tiver label válido.
    """
    frames, coordenadas = ler_csv(arquivo_csv)
    labels = ler_labels(arquivo_txt)
    deslocamento = None
    if tipo_dados == "com_ruido":
        chave = arquivo_csv.relative_to(PASTA_DADOS / tipo_dados).with_suffix("").as_posix()
        deslocamento = obter_deslocamentos().get(chave)
        if deslocamento is None:
            print(f"AVISO: sem deslocamento confiável, vídeo ignorado: {chave}")
            return None
    resultado = alinhar_csv_txt(frames, labels, deslocamento)
    associacoes = resultado["associacoes"]

    if not associacoes:
        print(f"AVISO: nenhum alinhamento válido em {arquivo_csv.name}")
        return None

    # Das associações (índice_csv, índice_txt, rótulo), separamos:
    #   - indices_csv : quais linhas do CSV serão usadas;
    #   - indices_usados : quais posições do TXT foram aproveitadas;
    #   - classes : o rótulo de cada quadro convertido para número (0-26).
    indices_csv = [a[0] for a in associacoes]
    indices_usados = {a[1] for a in associacoes}
    classes = [classe_para_numero(a[2]) for a in associacoes]

    # Estatísticas de qualidade do alinhamento:
    #   labels_sem_vetor  = rótulos válidos no TXT que não tinham quadro no CSV
    #                       (quadros em que a mão não foi detectada);
    #   vetores_sem_label = linhas do CSV sem rótulo válido (descartadas).
    indices_validos = {i for i, lbl in enumerate(labels) if label_valido(lbl)}
    labels_sem_vetor = len(indices_validos - indices_usados)
    vetores_sem_label = len(frames) - len(associacoes)

    # Guarda o caminho relativo do vídeo como identificador (útil para depurar) e
    # monta a sequência como uma tupla de tensores PyTorch: (X, y, nome).
    nome = str(arquivo_csv.relative_to(PASTA_DADOS))
    sequencia = (
        torch.from_numpy(coordenadas[indices_csv]),
        torch.tensor(classes, dtype=torch.long),
        nome,
    )

    diagnostico = {
        "tipo_dados": tipo_dados,
        "pessoa": pessoa,
        "arquivo": nome,
        "primeiro_frame": resultado["primeiro_frame"],
        "ultimo_frame": max(frames),
        "linhas_csv": len(frames),
        "labels_txt": len(labels),
        "validos_absoluto": resultado["validos_absoluto"],
        "validos_relativo": resultado["validos_relativo"],
        "modo_escolhido": resultado["modo"],
        "frames_utilizados": len(associacoes),
        "labels_sem_vetor": labels_sem_vetor,
        "vetores_sem_label": vetores_sem_label,
    }

    return sequencia, diagnostico


# Carrega TODOS os vídeos das pessoas pedidas, para um tipo de dado
# ('limpo' ou 'com_ruido'). Percorre pasta_pessoa recursivamente, procura o TXT de
# mesmo nome do CSV e ignora (com aviso) os vídeos sem TXT ou sem quadros válidos.
# Devolve a lista de sequências (uma por vídeo) e um DataFrame de diagnósticos.
# Obs.: na LSTM cada vídeo permanece como uma sequência separada; a ordem dos
# quadros dentro do vídeo é preservada, pois é ela que a LSTM usa.
def carregar_pessoas(tipo_dados, pessoas):
    sequencias, diagnosticos = [], []
    total_frames = 0
    total_labels_sem_vetor = 0
    total_vetores_sem_label = 0
    contagem_modo = {"absoluto": 0, "relativo": 0, "deslocamento": 0}

    for pessoa in pessoas:
        pasta_pessoa = PASTA_DADOS / tipo_dados / pessoa

        if not pasta_pessoa.exists():
            raise FileNotFoundError(f"Pasta não encontrada: {pasta_pessoa}")

        # rglob('*.csv') busca recursivamente; sorted() garante ordem estável entre execuções.
        arquivos_csv = sorted(pasta_pessoa.rglob("*.csv"))
        print(f"Pessoa {pessoa}: {len(arquivos_csv)} vídeos")

        for arquivo_csv in arquivos_csv:
            # O TXT tem o mesmo nome do CSV, trocando só a extensão.
            arquivo_txt = arquivo_csv.with_suffix(".txt")

            if not arquivo_txt.exists():
                print(f"AVISO: TXT ausente: {arquivo_csv}")
                continue

            video = carregar_video(arquivo_csv, arquivo_txt, tipo_dados, pessoa)
            if video is None:
                continue

            sequencia, diag = video
            sequencias.append(sequencia)
            diagnosticos.append(diag)

            contagem_modo[diag["modo_escolhido"]] += 1
            total_frames += diag["frames_utilizados"]
            total_labels_sem_vetor += diag["labels_sem_vetor"]
            total_vetores_sem_label += diag["vetores_sem_label"]

    if not sequencias:
        raise ValueError("Nenhuma sequência foi carregada")

    print(f"Vídeos carregados: {len(sequencias)}")
    print(f"Frames utilizados: {total_frames}")
    print(f"Alinhamento absoluto: {contagem_modo['absoluto']} vídeos")
    print(f"Alinhamento relativo: {contagem_modo['relativo']} vídeos")
    print(f"Alinhamento por deslocamento estimado: {contagem_modo['deslocamento']} vídeos")
    print(f"Labels sem vetor: {total_labels_sem_vetor}")
    print(f"Vetores sem label: {total_vetores_sem_label}")

    return sequencias, pd.DataFrame(diagnosticos)


# Soma o nº de quadros de todas as sequências (len(y) = quadros do vídeo).
def total_frames_sequencias(sequencias):
    return sum(len(y) for _, y, _ in sequencias)


# ============================================================
# DATALOADER
# ============================================================

# DATALOADER
# Os vídeos têm durações diferentes, mas um tensor precisa ter formato retangular.
# Esta função (usada pelo DataLoader para montar cada lote) resolve isso:
#   - completa X com zeros no final, até o tamanho do vídeo mais longo do lote;
#   - completa y com IGNORE_INDEX (-100) nas mesmas posições.
# Exemplo: vídeos de 100, 80 e 120 quadros -> X vira [3 x 120 x 63] e y [3 x 120];
# os 20 e 40 quadros extras dos vídeos mais curtos são "preenchimento".
# batch_first=True coloca a dimensão do lote primeiro: [lote, tempo, características].
def collate_sequencias(batch):
    """Junta vídeos de tamanhos diferentes, preenchendo X com 0 e y com IGNORE_INDEX."""
    xs = [item[0] for item in batch]
    ys = [item[1] for item in batch]
    return (
        pad_sequence(xs, batch_first=True, padding_value=0.0),
        pad_sequence(ys, batch_first=True, padding_value=IGNORE_INDEX),
    )


# Cria o DataLoader que entrega os vídeos em lotes de BATCH_SIZE.
# Com shuffle=True (só no treino) a ordem dos vídeos muda a cada época; o gerador
# com semente fixa torna esse embaralhamento repetível. Validação e teste usam
# shuffle=False.
def criar_loader(sequencias, shuffle=False):
    gerador = None
    if shuffle:
        gerador = torch.Generator()
        gerador.manual_seed(SEED)

    return DataLoader(
        sequencias,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=gerador,
        collate_fn=collate_sequencias,
    )


# ============================================================
# DISTRIBUIÇÃO / PESOS
# ============================================================

# Conta quantos quadros há de cada classe (bincount conta ocorrências de cada inteiro).
def contar_classes(sequencias):
    contagens = torch.zeros(NUM_CLASSES, dtype=torch.long)
    for _, y, _ in sequencias:
        contagens += torch.bincount(y, minlength=NUM_CLASSES)
    return contagens


# Tabela [classe, quantidade]; salva em distribuicao_treino.csv para cada fold.
def distribuicao_dataframe(sequencias):
    contagens = contar_classes(sequencias)
    return pd.DataFrame(
        {
            "classe": [numero_para_classe(c) for c in range(NUM_CLASSES)],
            "quantidade": contagens.tolist(),
        }
    )


# Imprime a contagem de quadros por classe no log.
def imprimir_distribuicao(sequencias, texto):
    contagens = contar_classes(sequencias)
    titulo(texto, largura=60)
    for classe in range(NUM_CLASSES):
        print(f"{numero_para_classe(classe)}: {int(contagens[classe])}")


# PESOS DAS CLASSES
# As classes podem ter números de quadros bem diferentes entre si (veja
# distribuicao_treino.csv). Sem correção, o modelo ganharia mais por acertar as
# classes frequentes. Aqui cada classe recebe peso proporcional a 1/raiz(n),
# onde n é o nº de quadros da classe: classes raras pesam mais. (A raiz suaviza o
# efeito; 1/n daria pesos muito extremos.)
# Depois os pesos são normalizados para ter média 1 entre as classes presentes.
# Classes sem nenhum exemplo no treino ficam com peso 0.
def calcular_pesos(sequencias):
    """Pesos 1/sqrt(frequência), normalizados para média 1 nas classes presentes."""
    contagens = contar_classes(sequencias).float()
    pesos = torch.zeros(NUM_CLASSES)
    presentes = contagens > 0

    pesos[presentes] = 1.0 / torch.sqrt(contagens[presentes])
    if presentes.any():
        pesos[presentes] /= pesos[presentes].mean()

    titulo("PESOS DAS CLASSES", largura=60)
    for classe in range(NUM_CLASSES):
        print(
            f"{numero_para_classe(classe)}: {pesos[classe]:.4f} "
            f"(n={int(contagens[classe])})"
        )

    return pesos


# ============================================================
# MODELO
# ============================================================

# MODELO
# Rede neural: LSTM -> camada linear.
# Arquitetura: 63 -> LSTM(128) -> 27, unidirecional e "many-to-many": para cada
# quadro de entrada a rede produz uma saída (uma previsão por quadro).
class LSTMClassificador(nn.Module):
    """LSTM unidirecional many-to-many: uma predição por frame."""

    def __init__(self):
        super().__init__()
        # Camada LSTM. input_size: nº de características por quadro. hidden_size: tamanho
        # do estado oculto. batch_first=True: entrada no formato [lote, tempo, carac.].
        # bidirectional=False: lê a sequência só do início para o fim, então a previsão de
        # um quadro usa apenas esse quadro e os ANTERIORES (nunca os futuros).
        self.lstm = nn.LSTM(
            input_size=INPUT_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            bidirectional=False,
        )
        # Camada linear que transforma o estado oculto (128) em 27 valores, um por classe.
        self.classificador = nn.Linear(HIDDEN_SIZE, NUM_CLASSES)

    # Passagem direta (como a rede calcula a saída).
    #   x          : [lote, tempo, 63]
    #   saida      : [lote, tempo, 128]  (estado oculto h_t de cada instante)
    #   retorno    : [lote, tempo, 27]   (logits: valores brutos por classe, ainda sem softmax)
    # O segundo valor devolvido pela LSTM (estados finais) é descartado em '_'.
    # O softmax NÃO está aqui: a função de perda CrossEntropyLoss já o inclui.
    def forward(self, x):
        saida, _ = self.lstm(x)
        return self.classificador(saida)


# ============================================================
# TREINO / AVALIAÇÃO
# ============================================================

# TREINO / AVALIAÇÃO
# A CrossEntropyLoss espera [N, classes] e [N]. Aqui "achatamos" lote e tempo
# juntos: [lote, tempo, 27] -> [lote*tempo, 27] e y -> [lote*tempo]. As posições de
# preenchimento (y = -100) são ignoradas pela perda (ignore_index).
def calcular_perda(funcao_perda, logits, y):
    return funcao_perda(logits.reshape(-1, NUM_CLASSES), y.reshape(-1))


def espelhar_x_aleatorio(X):
    """Aumento de dados: inverte o sinal de x em ~50% das amostras do lote.

    As colunas de x são 0, 3, 6, ... (x, y, z de cada um dos 21 pontos).
    Amostra = vídeo (LSTM, X com 3 dimensões) ou quadro (MLP, X com 2 dimensões).
    Os rótulos não mudam. As posições de padding da LSTM são zero e continuam zero.
    """
    if not ESPELHAR_TREINO:
        return X
    sorteio = (torch.rand(X.shape[0]) < 0.5).to(X.device)
    fator = torch.ones_like(X)
    fator[sorteio, ..., 0::3] = -1.0
    return X * fator


# Uma época de treino: passa por todos os lotes de treino, atualizando os pesos.
# Devolve (perda média por lote, acurácia no treino).
def treinar_epoca(modelo, loader, funcao_perda, otimizador, device):
    # Modo de treino (relevante para camadas como dropout; aqui não há, mas é a convenção).
    modelo.train()
    perda_total, batches, total, corretos = 0.0, 0, 0, 0

    for X, y in loader:
        X, y = X.to(device), y.to(device)
        X = espelhar_x_aleatorio(X)

        # Zera os gradientes acumulados do passo anterior.
        otimizador.zero_grad()
        # Passagem direta: calcula as previsões do lote.
        logits = modelo(X)
        perda = calcular_perda(funcao_perda, logits, y)
        # Retropropagação: calcula o gradiente da perda em relação a cada peso.
        perda.backward()
        # O Adam usa os gradientes para atualizar os pesos.
        otimizador.step()

        perda_total += perda.item()
        batches += 1

        with torch.no_grad():
            # Máscara que seleciona só as posições reais (não preenchimento).
            # Acurácia no treino = acertos / quadros reais. argmax escolhe a classe de maior
            # valor em cada quadro como previsão.
            mascara = y != IGNORE_INDEX
            previsoes = logits.argmax(dim=-1)
            corretos += (previsoes[mascara] == y[mascara]).sum().item()
            total += mascara.sum().item()

    return perda_total / batches, corretos / total


# AVALIAÇÃO (sem treinar)
# Avalia o modelo em um conjunto (validação ou teste). @torch.no_grad() desliga o
# cálculo de gradientes (economiza memória e tempo). Devolve (perda, acurácia
# geral, dicionário de acurácia por classe).
@torch.no_grad()
def avaliar(modelo, loader, funcao_perda, device):
    # Modo de avaliação.
    modelo.eval()
    perda_total, batches, total, corretos = 0.0, 0, 0, 0
    total_classe = torch.zeros(NUM_CLASSES, dtype=torch.long)
    corretos_classe = torch.zeros(NUM_CLASSES, dtype=torch.long)

    for X, y in loader:
        X, y = X.to(device), y.to(device)

        logits = modelo(X)
        perda_total += calcular_perda(funcao_perda, logits, y).item()
        batches += 1

        # Mesma máscara de antes: ignora o preenchimento nas contas de acurácia.
        mascara = y != IGNORE_INDEX
        y_valido = y[mascara]
        acertos = logits.argmax(dim=-1)[mascara] == y_valido

        corretos += acertos.sum().item()
        total += len(y_valido)

        y_cpu = y_valido.cpu()
        # Contagem por classe, para a acurácia por classe:
        #   total_classe[c]    += nº de quadros reais da classe c;
        #   corretos_classe[c] += nº desses quadros que o modelo acertou.
        # (y_cpu[acertos.cpu()] seleciona os rótulos dos quadros acertados.)
        total_classe += torch.bincount(y_cpu, minlength=NUM_CLASSES)
        corretos_classe += torch.bincount(y_cpu[acertos.cpu()], minlength=NUM_CLASSES)

    # Monta o dicionário por classe; classes sem exemplos ficam com NaN (não 0%).
    acuracia_por_classe = {}
    for classe in range(NUM_CLASSES):
        quantidade = int(total_classe[classe])
        acertos_classe = int(corretos_classe[classe])
        acuracia_por_classe[numero_para_classe(classe)] = {
            "total": quantidade,
            "corretos": acertos_classe,
            "acuracia": acertos_classe / quantidade if quantidade else np.nan,
        }

    return perda_total / batches, corretos / total, acuracia_por_classe


# ============================================================
# GRÁFICOS / MÉTRICAS
# ============================================================

# GRÁFICOS / MÉTRICAS
# Desenha as curvas de treino e validação ao longo das épocas e marca a melhor
# época com uma linha tracejada.
def _grafico_curvas(df, coluna_treino, coluna_val, escala, ylabel, titulo_plot,
                    melhor_epoca, caminho):
    plt.figure(figsize=(10, 6))
    plt.plot(df["epoca"], df[coluna_treino] * escala, label="Treino")
    plt.plot(df["epoca"], df[coluna_val] * escala, label="Validação")
    plt.axvline(melhor_epoca, linestyle="--", label=f"Melhor época ({melhor_epoca})")
    plt.xlabel("Época")
    plt.ylabel(ylabel)
    plt.title(titulo_plot)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(caminho, dpi=200)
    plt.close()


# Gera dois gráficos por fold: loss.png e acuracia.png.
def gerar_graficos(historico, pasta, fold, tipo, melhor_epoca):
    df = pd.DataFrame(historico)
    base = f"LSTM - Fold {fold:02d} - {tipo}"

    _grafico_curvas(df, "loss_treino", "loss_validacao", 1, "Loss",
                    f"{base} - Loss", melhor_epoca, pasta / "loss.png")
    _grafico_curvas(df, "acc_treino", "acc_validacao", 100, "Acurácia (%)",
                    f"{base} - Acurácia", melhor_epoca, pasta / "acuracia.png")


# Salva a acurácia por classe em CSV (uma linha por classe).
def salvar_por_classe(dados, caminho):
    linhas = [
        {
            "classe": classe,
            "total": info["total"],
            "corretos": info["corretos"],
            "acuracia": info["acuracia"],
            "acuracia_percentual": info["acuracia"] * 100,  # NaN * 100 = NaN
        }
        for classe, info in dados.items()
    ]
    pd.DataFrame(linhas).to_csv(caminho, index=False)


# Imprime a acurácia por classe no log.
def imprimir_por_classe(dados, texto):
    titulo(texto, largura=70)
    for classe, info in dados.items():
        acc = info["acuracia"]
        texto_acc = "N/A" if np.isnan(acc) else f"{acc * 100:.2f}%"
        print(f"{classe}: {texto_acc} ({info['corretos']}/{info['total']})")


# ============================================================
# EXECUÇÃO DE UM FOLD
# ============================================================

# EXECUÇÃO DE UM FOLD
# Imprime no log a configuração do fold (pessoas, dispositivo, hiperparâmetros).
def imprimir_cabecalho(fold, tipo, nome_treino, validacao, teste, device):
    titulo(f"LSTM UNIDIRECIONAL | FOLD {fold:02d} | TREINO {tipo.upper()}")
    print(f"Treino: {nome_treino} | Validação: {validacao} | Teste: {teste}")
    print(
        f"Device: {device} | Arquitetura: 63 -> LSTM({HIDDEN_SIZE}) -> 27 | "
        f"Camadas: {NUM_LAYERS} | Bidirecional: NÃO"
    )
    print(
        f"Batch: {BATCH_SIZE} vídeos | Máx. épocas: {MAX_EPOCHS} | "
        f"Patience: {PATIENCE} | Min delta: NÃO | LR: {LEARNING_RATE}"
    )
    print("Checkpoint: menor loss de validação")


# Salva em disco os pesos do modelo (state_dict) junto com metadados (arquitetura,
# hiperparâmetros, época, etc.), para poder reproduzir ou recarregar o modelo.
def salvar_checkpoint(caminho, modelo, metadados):
    torch.save(
        {
            "state_dict": modelo.state_dict(),
            "arquitetura": "LSTM_unidirecional_many_to_many",
            "input_size": INPUT_SIZE,
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "bidirectional": False,
            "num_classes": NUM_CLASSES,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "espelhar_treino": ESPELHAR_TREINO,
            "pesos_classes": "1/sqrt(frequencia)",
            **metadados,
        },
        caminho,
    )


# LOOP DE TREINAMENTO COM PARADA ANTECIPADA
# A cada época: (1) treina, (2) mede a perda na VALIDAÇÃO. Se a perda de validação
# for a menor já vista, guarda o modelo (checkpoint). Se ficar PATIENCE épocas seguidas
# sem melhorar, para. Assim evita-se o sobreajuste (overfitting) e fica guardado o
# modelo da MELHOR época, e não o da última.
def treinar(modelo, loader_treino, loader_validacao, funcao_perda, otimizador,
            device, caminho_modelo, metadados_base):
    """Loop de treino com early stopping. Retorna o resumo do treinamento."""
    menor_loss_val = float("inf")
    melhor_epoca = 0
    sem_melhora = 0
    epoca_final = 0
    historico = []

    for epoca in range(1, MAX_EPOCHS + 1):
        inicio_epoca = time.perf_counter()

        loss_treino, acc_treino = treinar_epoca(
            modelo, loader_treino, funcao_perda, otimizador, device
        )
        loss_val, acc_val, _ = avaliar(modelo, loader_validacao, funcao_perda, device)

        tempo_epoca = time.perf_counter() - inicio_epoca
        # Melhora estrita (sem 'min delta'): qualquer redução, por menor que seja, conta.
        melhorou = loss_val < menor_loss_val

        if melhorou:
            menor_loss_val = loss_val
            melhor_epoca = epoca
            sem_melhora = 0
            salvar_checkpoint(
                caminho_modelo,
                modelo,
                {
                    **metadados_base,
                    "melhor_epoca": melhor_epoca,
                    "menor_loss_validacao": menor_loss_val,
                    "acc_validacao_na_melhor_epoca": acc_val,
                },
            )
        else:
            sem_melhora += 1

        historico.append(
            {
                "epoca": epoca,
                "loss_treino": loss_treino,
                "loss_validacao": loss_val,
                "acc_treino": acc_treino,
                "acc_validacao": acc_val,
                "tempo_epoca_segundos": tempo_epoca,
                "melhor_ate_agora": melhorou,
                "epocas_sem_melhora": sem_melhora,
            }
        )

        print(
            f"Época {epoca:03d}/{MAX_EPOCHS} | "
            f"Loss treino {loss_treino:.4f} | Loss val {loss_val:.4f} | "
            f"Acc treino {acc_treino * 100:.2f}% | Acc val {acc_val * 100:.2f}% | "
            f"Sem melhora {sem_melhora}/{PATIENCE} | Tempo {tempo_epoca:.2f}s"
            f"{' <-- MELHOR' if melhorou else ''}"
        )

        epoca_final = epoca

        # Parada antecipada: nenhuma melhora há PATIENCE épocas.
        if sem_melhora >= PATIENCE:
            print(
                f"\nEARLY STOPPING: {PATIENCE} épocas consecutivas "
                f"sem melhora no loss de validação."
            )
            break

    return {
        "historico": historico,
        "melhor_epoca": melhor_epoca,
        "epoca_final": epoca_final,
        "menor_loss_validacao": menor_loss_val,
    }


# TESTE FINAL
# Carrega os vídeos da pessoa de teste na versão pedida e mede perda, acurácia geral
# e acurácia por classe. Usa a perda SEM pesos (funcao_perda_teste).
def testar_modelo(modelo, tipo_teste, pessoa_teste, funcao_perda, device, pasta_metricas):
    titulo(f"TESTE FINAL EM: {tipo_teste.upper()}")

    sequencias, diagnostico = carregar_pessoas(tipo_teste, [pessoa_teste])
    diagnostico.to_csv(
        pasta_metricas / f"diagnostico_alinhamento_teste_{tipo_teste}.csv", index=False
    )

    loss, acc, metricas_classes = avaliar(
        modelo, criar_loader(sequencias), funcao_perda, device
    )

    salvar_por_classe(
        metricas_classes, pasta_metricas / f"acuracia_por_classe_teste_{tipo_teste}.csv"
    )
    imprimir_por_classe(
        metricas_classes, f"ACURÁCIA POR CLASSE - TESTE {tipo_teste.upper()}"
    )

    print(f"Loss teste: {loss:.4f}")
    print(f"Acurácia geral teste: {acc * 100:.2f}%")

    return {
        "loss": loss,
        "acc": acc,
        "videos": len(sequencias),
        "frames": total_frames_sequencias(sequencias),
    }


# Carrega as pessoas e já grava o CSV de diagnóstico do alinhamento.
def carregar_e_salvar_diagnostico(tipo, pessoas, pasta_metricas, nome_arquivo):
    sequencias, diagnostico = carregar_pessoas(tipo, pessoas)
    diagnostico.to_csv(pasta_metricas / nome_arquivo, index=False)
    return sequencias


# Executa um fold completo para um tipo de dado: prepara pastas, carrega dados,
# treina, recarrega o melhor modelo e testa nas duas versões dos dados.
def executar_fold_interno(fold, tipo):
    configurar_seed()
    inicio_total = time.perf_counter()
    # Usa a GPU (CUDA) se houver; caso contrário, a CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Pega do dicionário FOLDS quem treina, valida e testa neste fold.
    config = FOLDS[fold]
    pessoas_treino = config["treino"]
    pessoa_validacao = config["validacao"]
    pessoa_teste = config["teste"]
    nome_treino = "".join(pessoas_treino)

    imprimir_cabecalho(fold, tipo, nome_treino, pessoa_validacao, pessoa_teste, device)

    # Pastas
    sufixo_fold = f"fold_{fold:02d}"
    pasta_graficos_fold = PASTA_GRAFICOS / tipo / sufixo_fold
    pasta_metricas_fold = PASTA_METRICAS / tipo / sufixo_fold
    pasta_modelos_tipo = PASTA_MODELOS / tipo

    for pasta in (pasta_graficos_fold, pasta_metricas_fold, pasta_modelos_tipo):
        pasta.mkdir(parents=True, exist_ok=True)

    # Dados
    print("\nCARREGANDO TREINO")
    seq_treino = carregar_e_salvar_diagnostico(
        tipo, pessoas_treino, pasta_metricas_fold,
        "diagnostico_alinhamento_treino.csv",
    )
    imprimir_distribuicao(seq_treino, "DISTRIBUIÇÃO DO TREINO")
    distribuicao_dataframe(seq_treino).to_csv(
        pasta_metricas_fold / "distribuicao_treino.csv", index=False
    )

    print("\nCARREGANDO VALIDAÇÃO")
    seq_val = carregar_e_salvar_diagnostico(
        tipo, [pessoa_validacao], pasta_metricas_fold,
        "diagnostico_alinhamento_validacao.csv",
    )

    # Perdas: treino/validação com pesos; teste sem pesos, para a loss
    # refletir diretamente os exemplos do conjunto de teste.
    # Os pesos das classes são calculados SÓ com o conjunto de treino. A perda de
    # treino e de validação usa esses pesos; a de teste não (para refletir os dados de
    # teste como são). ignore_index faz o preenchimento não contar.
    pesos = calcular_pesos(seq_treino).to(device)
    funcao_perda_treino = nn.CrossEntropyLoss(weight=pesos, ignore_index=IGNORE_INDEX)
    funcao_perda_teste = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    # Só o treino é embaralhado.
    loader_treino = criar_loader(seq_treino, shuffle=True)
    loader_val = criar_loader(seq_val)

    # Modelo
    # Cria o modelo (pesos iniciais aleatórios, repetíveis pela semente) e o move para a GPU/CPU.
    modelo = LSTMClassificador().to(device)
    numero_parametros = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    print(f"Parâmetros treináveis: {numero_parametros:,}")

    # Adam: otimizador que adapta o passo de cada peso. lr = taxa de aprendizado.
    otimizador = torch.optim.Adam(modelo.parameters(), lr=LEARNING_RATE)

    # Nome do arquivo do modelo: inclui fold, pessoas de treino/validação/teste e o tipo de treino.
    caminho_modelo = pasta_modelos_tipo / (
        f"{sufixo_fold}_{nome_treino}_{pessoa_validacao}_{pessoa_teste}"
        f"_treino_{tipo}.pth"
    )

    # Treinamento
    inicio_treinamento = time.perf_counter()

    # Treina e devolve o histórico por época e a melhor época.
    resultado_treino = treinar(
        modelo, loader_treino, loader_val, funcao_perda_treino, otimizador, device,
        caminho_modelo,
        metadados_base={
            "fold": fold,
            "tipo_treino": tipo,
            "treino": pessoas_treino,
            "validacao": pessoa_validacao,
            "teste": pessoa_teste,
            "numero_parametros": numero_parametros,
        },
    )

    tempo_treinamento = time.perf_counter() - inicio_treinamento
    historico = resultado_treino["historico"]
    melhor_epoca = resultado_treino["melhor_epoca"]
    epoca_final = resultado_treino["epoca_final"]
    menor_loss_val = resultado_treino["menor_loss_validacao"]

    # Histórico / gráficos
    pd.DataFrame(historico).to_csv(pasta_metricas_fold / "historico.csv", index=False)
    gerar_graficos(historico, pasta_graficos_fold, fold, tipo, melhor_epoca)

    # Recarrega o melhor modelo
    # Depois do treino, os pesos do modelo são os da ÚLTIMA época (que pode já estar
    # pior). Por isso recarregamos o checkpoint da MELHOR época (menor perda de validação).
    checkpoint = torch.load(caminho_modelo, map_location=device, weights_only=False)
    modelo.load_state_dict(checkpoint["state_dict"])
    modelo.eval()

    # Mede a validação com o melhor modelo, para registrar no resumo.
    _, acc_val_final, metricas_classes_val = avaliar(
        modelo, loader_val, funcao_perda_treino, device
    )
    salvar_por_classe(
        metricas_classes_val, pasta_metricas_fold / "acuracia_por_classe_validacao.csv"
    )
    imprimir_por_classe(
        metricas_classes_val, "ACURÁCIA POR CLASSE - VALIDAÇÃO - MELHOR MODELO"
    )

    # Testes finais
    resultados = []
    # O mesmo modelo (treinado numa versão) é testado nas DUAS versões da pessoa de
    # teste: 2 treinos x 2 testes = 4 combinações por fold (por isso 48 avaliações no total por arquitetura).
    for tipo_teste in TIPOS_DADOS:
        teste = testar_modelo(
            modelo, tipo_teste, pessoa_teste, funcao_perda_teste, device,
            pasta_metricas_fold,
        )
        resultados.append(
            {
                "fold": fold,
                "arquitetura": "LSTM_unidirecional",
                "tipo_treino": tipo,
                "tipo_teste": tipo_teste,
                "treino_pessoas": nome_treino,
                "validacao": pessoa_validacao,
                "teste_pessoa": pessoa_teste,
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "batch_size": BATCH_SIZE,
                "numero_parametros": numero_parametros,
                "videos_treino": len(seq_treino),
                "frames_treino": total_frames_sequencias(seq_treino),
                "videos_validacao": len(seq_val),
                "melhor_epoca": melhor_epoca,
                "epoca_final": epoca_final,
                "menor_loss_validacao": menor_loss_val,
                "acc_validacao_melhor_modelo": acc_val_final,
                "videos_teste": teste["videos"],
                "frames_teste": teste["frames"],
                "loss_teste": teste["loss"],
                "acc_teste": teste["acc"],
                "tempo_treinamento_segundos": tempo_treinamento,
            }
        )

    # Resumo
    tempo_total = time.perf_counter() - inicio_total
    resumo = pd.DataFrame(resultados)
    resumo["tempo_total_segundos"] = tempo_total
    resumo.to_csv(pasta_metricas_fold / "resumo_fold.csv", index=False)

    titulo(f"RESUMO FINAL - LSTM - FOLD {fold:02d} - {tipo.upper()}")
    print(
        f"Melhor época: {melhor_epoca} | Época final: {epoca_final} | "
        f"Menor loss val: {menor_loss_val:.6f} | Acc val: {acc_val_final * 100:.2f}%"
    )
    print(
        f"Tempo treinamento: {tempo_treinamento:.2f}s | "
        f"Tempo total: {tempo_total:.2f}s | Parâmetros: {numero_parametros:,}"
    )
    for r in resultados:
        print(
            f"Teste {r['tipo_teste']}: Loss {r['loss_teste']:.4f} | "
            f"Acc {r['acc_teste'] * 100:.2f}%"
        )
    print(
        f"Modelo: {caminho_modelo}\n"
        f"Gráficos: {pasta_graficos_fold}\n"
        f"Métricas: {pasta_metricas_fold}"
    )

    return resultados


# Roda um fold gravando todo o texto impresso também em logs/<tipo>/fold_XX.log (via Tee).
def executar_fold(fold, tipo):
    """Executa um fold duplicando toda a saída do console em um arquivo de log."""
    pasta_log_tipo = PASTA_LOGS / tipo
    pasta_log_tipo.mkdir(parents=True, exist_ok=True)
    caminho_log = pasta_log_tipo / f"fold_{fold:02d}.log"

    with open(caminho_log, "w", encoding="utf-8") as arquivo_log:
        with redirect_stdout(Tee(sys.stdout, arquivo_log)):
            resultados = executar_fold_interno(fold, tipo)

    print(f"Log salvo em: {caminho_log}")
    return resultados


# ============================================================
# MAIN
# ============================================================

# ENTRADA DO PROGRAMA
# Lê os argumentos da linha de comando: --fold N, --tipo limpo|com_ruido ou --all.
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, choices=range(1, NUM_FOLDS + 1))
    parser.add_argument("--tipo", choices=TIPOS_DADOS)
    parser.add_argument("--all", action="store_true")
    return parser.parse_args()


# Imprime uma linha por avaliação no fim da execução.
def imprimir_resultado_final(resultados):
    titulo("PROCESSO CONCLUÍDO")
    for r in resultados:
        print(
            f"Fold {r['fold']:02d} | "
            f"Treino {r['tipo_treino']} | "
            f"Teste {r['tipo_teste']} | "
            f"Melhor época {r['melhor_epoca']} | "
            f"Loss val {r['menor_loss_validacao']:.4f} | "
            f"Loss teste {r['loss_teste']:.4f} | "
            f"Acc teste {r['acc_teste'] * 100:.2f}%"
        )


# Programa principal: cria as pastas, roda os folds pedidos e salva os CSVs de resultados.
def main():
    args = parse_args()

    for pasta in (PASTA_RESULTADOS, PASTA_MODELOS, PASTA_GRAFICOS,
                  PASTA_LOGS, PASTA_METRICAS):
        pasta.mkdir(parents=True, exist_ok=True)

    # --all roda os 24 treinamentos (2 tipos x 12 folds) em sequência, salvando
    # resultados_completos.csv a cada fold (assim nada se perde se a execução parar).
    if args.all:
        resultados = []
        for tipo in TIPOS_DADOS:
            for fold in range(1, NUM_FOLDS + 1):
                resultados.extend(executar_fold(fold, tipo))
                pd.DataFrame(resultados).to_csv(
                    PASTA_RESULTADOS / "resultados_completos.csv", index=False
                )
    else:
        if args.fold is None or args.tipo is None:
            raise ValueError("Use --fold N --tipo limpo|com_ruido ou --all")

        resultados = executar_fold(args.fold, args.tipo)
        pd.DataFrame(resultados).to_csv(
            PASTA_RESULTADOS / f"resultado_fold_{args.fold:02d}_{args.tipo}.csv",
            index=False,
        )

    imprimir_resultado_final(resultados)


# Só executa main() se o arquivo for rodado diretamente (não se for importado).
if __name__ == "__main__":
    main()