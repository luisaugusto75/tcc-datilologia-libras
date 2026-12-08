# ================================================================
# MLP PARA RECONHECIMENTO DE DATILOLOGIA
# ================================================================
# O que este script faz, em uma frase:
#   treina um Perceptron Multicamadas (MLP) que classifica CADA quadro de forma
#   INDEPENDENTE (sem olhar os quadros vizinhos) a partir das 63 coordenadas da
#   mão extraídas pelo MediaPipe, prevendo A-Z ou '*' (transição), em 12 "folds"
#   separados por pessoa.
#
# Diferença para o script da LSTM: aqui todos os quadros de todos os vídeos são
# juntados em uma única tabela [quadros x 63] e embaralhados; a ordem temporal
# não é usada. A estrutura do restante (alinhamento, folds, perda ponderada,
# parada antecipada, teste nas duas versões) é a mesma da LSTM.
#
# Fluxo geral (uma execução = um fold + um tipo de dado):
#   1. Lê CSVs (coordenadas) e TXTs (rótulos) e alinha cada linha ao seu rótulo.
#   2. Treina nos quadros das 2 pessoas de TREINO; usa a pessoa de VALIDAÇÃO para
#      decidir quando parar e qual versão do modelo guardar.
#   3. Carrega o melhor modelo e o testa na pessoa de TESTE, nas duas versões.
#   4. Salva CSVs de métricas, gráficos, logs e o checkpoint.
#
# Como rodar:
#   python mlp.py --fold 1 --tipo limpo
#   python mlp.py --all        (os 24 treinamentos)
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
from torch.utils.data import DataLoader, TensorDataset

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
PASTA_RESULTADOS = PASTA_PROJETO / "resultados_mlp"
PASTA_MODELOS = PASTA_RESULTADOS / "modelos"
PASTA_GRAFICOS = PASTA_RESULTADOS / "graficos"
PASTA_LOGS = PASTA_RESULTADOS / "logs"
PASTA_METRICAS = PASTA_RESULTADOS / "metricas"

# Arquitetura: INPUT_SIZE = 63 características por quadro (21 pontos x 3 coordenadas);
# HIDDEN_SIZE = 256 neurônios em CADA uma das duas camadas ocultas;
# NUM_CLASSES = 27 (26 letras + '*' de transição).
INPUT_SIZE = 63
HIDDEN_SIZE = 256
NUM_CLASSES = 27

# Hiperparâmetros: BATCH_SIZE = 32 QUADROS por passo de otimização (no MLP o lote é
# de quadros soltos, não de vídeos). MAX_EPOCHS, PATIENCE (parada antecipada),
# LEARNING_RATE (passo do Adam) e SEED (repetibilidade) têm o mesmo papel da LSTM.
BATCH_SIZE = 32
MAX_EPOCHS = 1000
PATIENCE = 100
LEARNING_RATE = 0.001
SEED = 42
ESPELHAR_TREINO = True  # espelha x em ~50% das amostras no treino (não na validação/teste)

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
    print("\n")
    print("=" * largura)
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
    if modo not in ("absoluto", "relativo"):
        raise ValueError(f"Modo inválido: {modo}")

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
        raise ValueError(f"{arquivo_csv.name}: faltam frame ou timestamp_ms.")

    # Remove 'frame' e 'timestamp_ms': essas colunas só dizem onde o quadro estava
    # no vídeo e NÃO são características de entrada. O que sobra são as 63 coordenadas,
    # convertidas para float32 (precisão usada pelo PyTorch).
    coordenadas = df.drop(columns=["frame", "timestamp_ms"]).to_numpy(dtype=np.float32)

    if coordenadas.shape[1] != INPUT_SIZE:
        raise ValueError(
            f"{arquivo_csv.name}: esperadas {INPUT_SIZE} coordenadas, "
            f"encontradas {coordenadas.shape[1]}."
        )

    if np.isnan(coordenadas).any():
        raise ValueError(f"{arquivo_csv.name}: existem NaN.")

    return df["frame"].astype(int).tolist(), coordenadas


# Lê o TXT de rótulos, no formato "A, A, *, B, ..." (colchetes opcionais), e
# devolve uma lista de strings, uma por quadro do vídeo original.
def ler_labels(arquivo_txt):
    conteudo = arquivo_txt.read_text(encoding="utf-8").strip().strip("[]")
    return [item.strip() for item in conteudo.split(",") if item.strip()]


# CARREGAMENTO
# Carrega UM vídeo: lê CSV e TXT, alinha os dois e devolve
#   (coordenadas dos quadros válidos, classes de cada quadro, diagnóstico).
# Retorna None se nenhum quadro do vídeo tiver rótulo válido.
def carregar_video(arquivo_csv, arquivo_txt, tipo_dados, pessoa):
    """Carrega um vídeo. Retorna None se não houver frame válido."""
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
        print(f"AVISO: nenhum frame válido em {arquivo_csv.name}")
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

    diagnostico = {
        "tipo_dados": tipo_dados,
        "pessoa": pessoa,
        "arquivo": str(arquivo_csv.relative_to(PASTA_DADOS)),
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

    return coordenadas[indices_csv], classes, diagnostico


# Carrega TODOS os vídeos das pessoas pedidas (para um tipo de dado) e JUNTA os
# quadros de todos eles em um único tensor X [total_de_quadros x 63] e um tensor
# y [total_de_quadros]. A informação de a qual vídeo cada quadro pertence é perdida
# de propósito: o MLP trata cada quadro como um exemplo independente.
def carregar_pessoas(tipo_dados, pessoas):
    dados_x, dados_y, diagnosticos = [], [], []
    total_frames = 0
    total_labels_sem_vetor = 0
    total_vetores_sem_label = 0
    contagem_modo = {"absoluto": 0, "relativo": 0, "deslocamento": 0}

    for pessoa in pessoas:
        pasta_pessoa = PASTA_DADOS / tipo_dados / pessoa

        if not pasta_pessoa.exists():
            raise FileNotFoundError(f"Pasta não encontrada:\n{pasta_pessoa}")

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
                # O modo ainda era contado no código original, mesmo sem frames válidos.
                continue

            coords, classes, diag = video
            dados_x.append(coords)
            dados_y.extend(classes)
            diagnosticos.append(diag)

            contagem_modo[diag["modo_escolhido"]] += 1
            total_frames += diag["frames_utilizados"]
            total_labels_sem_vetor += diag["labels_sem_vetor"]
            total_vetores_sem_label += diag["vetores_sem_label"]

    if not dados_x:
        raise ValueError("Nenhum dado foi carregado.")

    # Empilha as matrizes de todos os vídeos em uma só (concatenate) e converte para tensor PyTorch.
    X = torch.from_numpy(np.concatenate(dados_x, axis=0))
    y = torch.tensor(dados_y, dtype=torch.long)

    print(f"Vídeos carregados: {len(dados_x)}")
    print(f"Frames utilizados: {total_frames}")
    print(f"Alinhamento absoluto: {contagem_modo['absoluto']} vídeos")
    print(f"Alinhamento relativo: {contagem_modo['relativo']} vídeos")
    print(f"Alinhamento por deslocamento estimado: {contagem_modo['deslocamento']} vídeos")
    print(f"Labels sem vetor: {total_labels_sem_vetor}")
    print(f"Vetores sem label: {total_vetores_sem_label}")

    return X, y, pd.DataFrame(diagnosticos)


# ============================================================
# DISTRIBUIÇÃO / PESOS
# ============================================================

# Conta quantos quadros há de cada classe (bincount conta ocorrências de cada inteiro).
def contar_classes(y):
    return torch.bincount(y, minlength=NUM_CLASSES)


# Tabela [classe, quantidade]; salva em distribuicao_treino.csv para cada fold.
def distribuicao_dataframe(y):
    contagens = contar_classes(y)
    return pd.DataFrame(
        {
            "classe": [numero_para_classe(c) for c in range(NUM_CLASSES)],
            "quantidade": contagens.tolist(),
        }
    )


# Imprime a contagem de quadros por classe no log.
def imprimir_distribuicao(y, texto):
    contagens = contar_classes(y)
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
def calcular_pesos(y):
    """Pesos 1/sqrt(frequência), normalizados para média 1 nas classes presentes."""
    contagens = contar_classes(y).float()
    pesos = torch.zeros(NUM_CLASSES, dtype=torch.float32)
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
# MODELO / DATALOADER
# ============================================================

# MODELO / DATALOADER
# Rede neural totalmente conectada (MLP): 63 -> 256 -> 256 -> 27.
class MLPClassificador(nn.Module):

    def __init__(self):
        super().__init__()
        # nn.Sequential executa as camadas em ordem:
        #   Linear(63, 256)  : combinação linear das 63 entradas em 256 valores;
        #   ReLU             : zera valores negativos (não linearidade);
        #   Linear(256, 256) + ReLU : segunda camada oculta;
        #   Linear(256, 27)  : saída com um valor (logit) por classe, SEM softmax
        #                      (o softmax está dentro da CrossEntropyLoss).
        self.rede = nn.Sequential(
            nn.Linear(INPUT_SIZE, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, NUM_CLASSES),
        )

    # Entrada x: [lote, 63] -> saída: [lote, 27]. Cada linha (quadro) é processada separadamente.
    def forward(self, x):
        return self.rede(x)


# Cria o DataLoader que entrega os quadros em lotes de 32. TensorDataset junta X e y
# para que cada quadro venha com seu rótulo. Só o treino é embaralhado
# (shuffle=True), com gerador de semente fixa para ser repetível.
def criar_loader(X, y, shuffle=False):
    gerador = None
    if shuffle:
        gerador = torch.Generator()
        gerador.manual_seed(SEED)

    return DataLoader(
        TensorDataset(X, y),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=gerador,
    )


# ============================================================
# TREINO / AVALIAÇÃO
# ============================================================

# TREINO / AVALIAÇÃO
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


# Uma época de treino: passa por todos os lotes de treino atualizando os pesos.
# Devolve (perda média, acurácia no treino).
def treinar_epoca(modelo, loader, funcao_perda, otimizador, device):
    # Modo de treino (relevante para camadas como dropout; aqui não há, mas é a convenção).
    modelo.train()
    perda_total, total, corretos = 0.0, 0, 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        X_batch = espelhar_x_aleatorio(X_batch)

        # Zera os gradientes acumulados do passo anterior.
        otimizador.zero_grad()
        # Passagem direta: calcula os 27 logits de cada quadro do lote.
        logits = modelo(X_batch)
        # Entropia cruzada (ponderada pelos pesos das classes, no treino) entre os logits e os rótulos reais.
        perda = funcao_perda(logits, y_batch)
        # Retropropagação: calcula o gradiente da perda em relação a cada peso.
        perda.backward()
        # O Adam usa os gradientes para atualizar os pesos.
        otimizador.step()

        # perda.item() é a perda MÉDIA do lote; multiplicar pelo tamanho do lote e dividir
        # depois pelo total de quadros dá a média ponderada pelo tamanho dos lotes
        # (o último lote pode ser menor que 32).
        perda_total += perda.item() * len(y_batch)
        # argmax escolhe a classe de maior logit como previsão; conta quantas batem com o rótulo.
        corretos += (logits.argmax(dim=1) == y_batch).sum().item()
        total += len(y_batch)

    return perda_total / total, corretos / total


# AVALIAÇÃO (sem treinar)
# Avalia o modelo em um conjunto (validação ou teste). @torch.no_grad() desliga o
# cálculo de gradientes (economiza memória e tempo). Devolve (perda, acurácia
# geral, dicionário de acurácia por classe).
@torch.no_grad()
def avaliar(modelo, loader, funcao_perda, device):
    # Modo de avaliação.
    modelo.eval()
    perda_total, total, corretos = 0.0, 0, 0
    total_classe = torch.zeros(NUM_CLASSES, dtype=torch.long)
    corretos_classe = torch.zeros(NUM_CLASSES, dtype=torch.long)

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        logits = modelo(X_batch)
        perda_total += funcao_perda(logits, y_batch).item() * len(y_batch)

        # Previsão de cada quadro = classe com maior logit; 'acertos' marca quais coincidem com o rótulo real.
        previsoes = logits.argmax(dim=1)
        acertos = previsoes == y_batch

        corretos += acertos.sum().item()
        total += len(y_batch)

        y_cpu = y_batch.cpu()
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
            "acuracia": acertos_classe / quantidade if quantidade > 0 else float("nan"),
        }

    return perda_total / total, corretos / total, acuracia_por_classe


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
    plt.axvline(x=melhor_epoca, linestyle="--", label=f"Melhor época ({melhor_epoca})")
    plt.xlabel("Época")
    plt.ylabel(ylabel)
    plt.title(titulo_plot)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(caminho, dpi=200)
    plt.close()


# Gera dois gráficos por fold: loss.png e acuracia.png.
def gerar_graficos(historico, pasta_saida, numero_fold, tipo_treino, melhor_epoca):
    df = pd.DataFrame(historico)
    base = f"MLP - Fold {numero_fold:02d} - {tipo_treino}"

    _grafico_curvas(df, "loss_treino", "loss_validacao", 1, "Loss",
                    f"{base} - Loss", melhor_epoca, pasta_saida / "loss.png")
    _grafico_curvas(df, "acc_treino", "acc_validacao", 100, "Acurácia (%)",
                    f"{base} - Acurácia", melhor_epoca, pasta_saida / "acuracia.png")


# Salva a acurácia por classe em CSV (uma linha por classe).
def salvar_metricas_por_classe(dados, caminho):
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
def imprimir_metricas_por_classe(dados, texto):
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
def imprimir_cabecalho(numero_fold, tipo_treino, nome_treino, validacao, teste, device):
    titulo(f"MLP | FOLD {numero_fold:02d} | TREINO {tipo_treino.upper()}")
    print(f"Treino: {nome_treino}")
    print(f"Validação: {validacao}")
    print(f"Teste: {teste}")
    print(f"Device: {device}")
    print(f"Arquitetura: {INPUT_SIZE} -> {HIDDEN_SIZE} -> {HIDDEN_SIZE} -> {NUM_CLASSES}")
    print(f"Batch size: {BATCH_SIZE} frames")
    print(f"Máximo de épocas: {MAX_EPOCHS}")
    print(f"Patience: {PATIENCE}")
    print("Min delta: NÃO")
    print("Critério do checkpoint: menor loss de validação")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Seed: {SEED}")


# Salva em disco os pesos do modelo (state_dict) junto com metadados (arquitetura,
# hiperparâmetros, época, etc.), para poder reproduzir ou recarregar o modelo.
def salvar_checkpoint(caminho, modelo, metadados):
    torch.save(
        {
            "state_dict": modelo.state_dict(),
            "arquitetura": "MLP_63_256_256_27",
            "input_size": INPUT_SIZE,
            "hidden_size": HIDDEN_SIZE,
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
    epocas_sem_melhora = 0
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
        novo_melhor = loss_val < menor_loss_val

        if novo_melhor:
            menor_loss_val = loss_val
            melhor_epoca = epoca
            epocas_sem_melhora = 0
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
            epocas_sem_melhora += 1

        historico.append(
            {
                "epoca": epoca,
                "loss_treino": loss_treino,
                "loss_validacao": loss_val,
                "acc_treino": acc_treino,
                "acc_validacao": acc_val,
                "tempo_epoca_segundos": tempo_epoca,
                "melhor_ate_agora": novo_melhor,
                "epocas_sem_melhora": epocas_sem_melhora,
            }
        )

        print(
            f"Época {epoca:03d}/{MAX_EPOCHS} | "
            f"Loss treino: {loss_treino:.4f} | "
            f"Loss val: {loss_val:.4f} | "
            f"Acc treino: {acc_treino * 100:.2f}% | "
            f"Acc val: {acc_val * 100:.2f}% | "
            f"Sem melhora: {epocas_sem_melhora}/{PATIENCE} | "
            f"Tempo: {tempo_epoca:.2f}s"
            f"{' <-- MELHOR' if novo_melhor else ''}"
        )

        epoca_final = epoca

        # Parada antecipada: nenhuma melhora há PATIENCE épocas.
        if epocas_sem_melhora >= PATIENCE:
            print("\n")
            print(
                f"EARLY STOPPING: {PATIENCE} épocas consecutivas "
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

    X_teste, y_teste, diagnostico = carregar_pessoas(tipo_teste, [pessoa_teste])
    diagnostico.to_csv(
        pasta_metricas / f"diagnostico_alinhamento_teste_{tipo_teste}.csv", index=False
    )

    loss, acc, metricas_classes = avaliar(
        modelo, criar_loader(X_teste, y_teste), funcao_perda, device
    )

    salvar_metricas_por_classe(
        metricas_classes, pasta_metricas / f"acuracia_por_classe_teste_{tipo_teste}.csv"
    )
    imprimir_metricas_por_classe(
        metricas_classes, f"ACURÁCIA POR CLASSE - TESTE {tipo_teste.upper()}"
    )

    print("\n")
    print(f"Loss teste: {loss:.4f}")
    print(f"Acurácia geral teste: {acc * 100:.2f}%")

    return {"loss": loss, "acc": acc, "frames": len(X_teste)}


# Carrega as pessoas e já grava o CSV de diagnóstico do alinhamento.
def carregar_e_salvar_diagnostico(tipo, pessoas, pasta_metricas, nome_arquivo):
    X, y, diagnostico = carregar_pessoas(tipo, pessoas)
    diagnostico.to_csv(pasta_metricas / nome_arquivo, index=False)
    return X, y


# Executa um fold completo para um tipo de dado: prepara pastas, carrega dados,
# treina, recarrega o melhor modelo e testa nas duas versões dos dados.
def executar_fold_interno(numero_fold, tipo_treino):
    configurar_seed()
    inicio_total = time.perf_counter()
    # Usa a GPU (CUDA) se houver; caso contrário, a CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Pega do dicionário FOLDS quem treina, valida e testa neste fold.
    config = FOLDS[numero_fold]
    pessoas_treino = config["treino"]
    pessoa_validacao = config["validacao"]
    pessoa_teste = config["teste"]
    nome_treino = "".join(pessoas_treino)

    imprimir_cabecalho(
        numero_fold, tipo_treino, nome_treino, pessoa_validacao, pessoa_teste, device
    )

    # Pastas
    sufixo_fold = f"fold_{numero_fold:02d}"
    pasta_graficos_fold = PASTA_GRAFICOS / tipo_treino / sufixo_fold
    pasta_metricas_fold = PASTA_METRICAS / tipo_treino / sufixo_fold
    pasta_modelos_tipo = PASTA_MODELOS / tipo_treino

    for pasta in (pasta_graficos_fold, pasta_metricas_fold, pasta_modelos_tipo):
        pasta.mkdir(parents=True, exist_ok=True)

    # Dados
    print("\nCARREGANDO TREINO")
    X_treino, y_treino = carregar_e_salvar_diagnostico(
        tipo_treino, pessoas_treino, pasta_metricas_fold,
        "diagnostico_alinhamento_treino.csv",
    )
    imprimir_distribuicao(y_treino, "DISTRIBUIÇÃO DO TREINO")
    distribuicao_dataframe(y_treino).to_csv(
        pasta_metricas_fold / "distribuicao_treino.csv", index=False
    )

    print("\nCARREGANDO VALIDAÇÃO")
    X_val, y_val = carregar_e_salvar_diagnostico(
        tipo_treino, [pessoa_validacao], pasta_metricas_fold,
        "diagnostico_alinhamento_validacao.csv",
    )

    # Perdas: treino/validação com pesos; teste sem pesos, para a loss
    # refletir diretamente os exemplos do conjunto de teste.
    # Os pesos das classes são calculados SÓ com o conjunto de treino. A perda de treino e
    # de validação usa esses pesos; a de teste não (para refletir os dados de teste como são).
    pesos = calcular_pesos(y_treino).to(device)
    funcao_perda_treino = nn.CrossEntropyLoss(weight=pesos)
    funcao_perda_teste = nn.CrossEntropyLoss()

    # Só o treino é embaralhado.
    loader_treino = criar_loader(X_treino, y_treino, shuffle=True)
    loader_val = criar_loader(X_val, y_val)

    # Modelo
    # Cria o modelo (pesos iniciais aleatórios, repetíveis pela semente) e o move para a GPU/CPU.
    modelo = MLPClassificador().to(device)
    numero_parametros = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    print(f"\nParâmetros treináveis: {numero_parametros:,}")

    # Adam: otimizador que adapta o passo de cada peso. lr = taxa de aprendizado.
    otimizador = torch.optim.Adam(modelo.parameters(), lr=LEARNING_RATE)

    # Nome do arquivo do modelo: inclui fold, pessoas de treino/validação/teste e o tipo de treino.
    caminho_modelo = pasta_modelos_tipo / (
        f"{sufixo_fold}_{nome_treino}_{pessoa_validacao}_{pessoa_teste}"
        f"_treino_{tipo_treino}.pth"
    )

    # Treinamento
    titulo("INICIANDO TREINAMENTO")
    print()
    inicio_treinamento = time.perf_counter()

    # Treina e devolve o histórico por época e a melhor época.
    resultado_treino = treinar(
        modelo, loader_treino, loader_val, funcao_perda_treino, otimizador, device,
        caminho_modelo,
        metadados_base={
            "fold": numero_fold,
            "tipo_treino": tipo_treino,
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
    gerar_graficos(historico, pasta_graficos_fold, numero_fold, tipo_treino, melhor_epoca)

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
    salvar_metricas_por_classe(
        metricas_classes_val, pasta_metricas_fold / "acuracia_por_classe_validacao.csv"
    )
    imprimir_metricas_por_classe(
        metricas_classes_val, "ACURÁCIA POR CLASSE - VALIDAÇÃO - MELHOR MODELO"
    )

    # Testes finais
    resultados_teste = []
    # O mesmo modelo (treinado numa versão) é testado nas DUAS versões da pessoa de
    # teste: 2 treinos x 2 testes = 4 combinações por fold (por isso 48 avaliações no total por arquitetura).
    for tipo_teste in TIPOS_DADOS:
        teste = testar_modelo(
            modelo, tipo_teste, pessoa_teste, funcao_perda_teste, device,
            pasta_metricas_fold,
        )
        resultados_teste.append(
            {
                "fold": numero_fold,
                "arquitetura": "MLP",
                "tipo_treino": tipo_treino,
                "tipo_teste": tipo_teste,
                "treino_pessoas": nome_treino,
                "validacao": pessoa_validacao,
                "teste_pessoa": pessoa_teste,
                "hidden_size": HIDDEN_SIZE,
                "batch_size": BATCH_SIZE,
                "numero_parametros": numero_parametros,
                "frames_treino": len(X_treino),
                "frames_validacao": len(X_val),
                "melhor_epoca": melhor_epoca,
                "epoca_final": epoca_final,
                "menor_loss_validacao": menor_loss_val,
                "acc_validacao_melhor_modelo": acc_val_final,
                "frames_teste": teste["frames"],
                "loss_teste": teste["loss"],
                "acc_teste": teste["acc"],
                "tempo_treinamento_segundos": tempo_treinamento,
            }
        )

    # Resumo
    tempo_total = time.perf_counter() - inicio_total
    resumo = pd.DataFrame(resultados_teste)
    resumo["tempo_total_segundos"] = tempo_total
    resumo.to_csv(pasta_metricas_fold / "resumo_fold.csv", index=False)

    titulo(f"RESUMO FINAL - MLP - FOLD {numero_fold:02d} - {tipo_treino.upper()}")
    print(f"Arquitetura: {INPUT_SIZE} -> {HIDDEN_SIZE} -> {HIDDEN_SIZE} -> {NUM_CLASSES}")
    print(f"Parâmetros treináveis: {numero_parametros:,}")
    print(f"Melhor época: {melhor_epoca}")
    print(f"Época final: {epoca_final}")
    print(f"Menor loss de validação: {menor_loss_val:.6f}")
    print(f"Acurácia da validação no melhor modelo: {acc_val_final * 100:.2f}%")
    print(f"Tempo de treinamento: {tempo_treinamento:.2f} segundos")
    print(f"Tempo total: {tempo_total:.2f} segundos")

    for resultado in resultados_teste:
        print("\n")
        print(f"Teste {resultado['tipo_teste']}:")
        print(f"  Loss: {resultado['loss_teste']:.4f}")
        print(f"  Acurácia geral: {resultado['acc_teste'] * 100:.2f}%")

    print(f"\nModelo salvo em:\n{caminho_modelo}")
    print(f"\nGráficos salvos em:\n{pasta_graficos_fold}")
    print(f"\nMétricas salvas em:\n{pasta_metricas_fold}")

    return resultados_teste


# Roda um fold gravando todo o texto impresso também em logs/<tipo>/fold_XX.log (via Tee).
def executar_fold(numero_fold, tipo_treino):
    """Executa um fold duplicando toda a saída do console em um arquivo de log."""
    pasta_log_tipo = PASTA_LOGS / tipo_treino
    pasta_log_tipo.mkdir(parents=True, exist_ok=True)
    caminho_log = pasta_log_tipo / f"fold_{numero_fold:02d}.log"

    with open(caminho_log, "w", encoding="utf-8") as arquivo_log:
        with redirect_stdout(Tee(sys.stdout, arquivo_log)):
            resultados = executar_fold_interno(numero_fold, tipo_treino)

    print(f"\nLog salvo em:\n{caminho_log}")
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
        resultados_completos = []
        for tipo_treino in TIPOS_DADOS:
            for numero_fold in range(1, NUM_FOLDS + 1):
                resultados_completos.extend(executar_fold(numero_fold, tipo_treino))
                pd.DataFrame(resultados_completos).to_csv(
                    PASTA_RESULTADOS / "resultados_completos.csv", index=False
                )
    else:
        if args.fold is None or args.tipo is None:
            raise ValueError(
                "Use --fold N --tipo limpo|com_ruido ou --all."
            )

        resultados_completos = executar_fold(args.fold, args.tipo)
        pd.DataFrame(resultados_completos).to_csv(
            PASTA_RESULTADOS / f"resultado_fold_{args.fold:02d}_{args.tipo}.csv",
            index=False,
        )

    imprimir_resultado_final(resultados_completos)


# Só executa main() se o arquivo for rodado diretamente (não se for importado).
if __name__ == "__main__":
    main()