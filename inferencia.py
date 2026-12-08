"""
INFERÊNCIA COM OS MELHORES MODELOS + PÓS-PROCESSAMENTO DETERMINÍSTICO

O que este script faz
---------------------
Para cada combinação de arquitetura (MLP, LSTM) e tipo de treino (limpo,
com_ruido), percorre os 12 folds. Em cada fold:
  1. localiza o checkpoint salvo pelo script de treino (melhor época, isto é,
     menor perda de validação);
  2. aplica o modelo a UM vídeo de cada palavra (o primeiro, de menor número) da
     PESSOA DE TESTE do fold, isto é, 26 vídeos por fold (ver --videos-por-palavra);
  3. converte as previsões em uma sequência de caracteres (uma letra, ou '*',
     por linha do CSV);
  4. passa essa sequência pelas etapas determinísticas do pós-processamento de
     Lima e Macedo (filtragem de ruídos, sem fusão de trechos, e correção de
     repetições excessivas).

Saída (dentro da pasta onde este arquivo está, ao lado de resultados_mlp/ e
resultados_lstm/):

  resultados_inferencia/
      mlp_limpo/
          inferencia_pura_teste_com_ruido.txt
          pos_processamento_L4_teste_com_ruido.txt
      mlp_com_ruido/   ...
      lstm_limpo/      ...
      lstm_com_ruido/  ...

Formato dos arquivos: uma linha por (fold, vídeo), com 4 campos separados por TAB:

  fold  <TAB>  pessoa_de_teste  <TAB>  caminho_do_csv  <TAB>  sequência

A linha i do arquivo de pós-processamento corresponde à linha i do arquivo de
inferência pura. Cada arquivo tem 12 folds x 26 palavras = 312 linhas. Como cada
pessoa é teste em 3 folds, o mesmo vídeo aparece 3 vezes (uma por modelo), o que
é esperado.

Como rodar (a partir da pasta do projeto):
  python inferencia.py                          (tudo: 2 arquiteturas x 2 treinos x 12 folds)
  python inferencia.py --limiar 6               (outro valor de L)
  python inferencia.py --videos-por-palavra 0   (todos os vídeos de cada palavra)
  python inferencia.py --com-fusao              (variante com fusão de trechos; não é a de Lima e Macedo)
  python inferencia.py --tipo-teste ambos       (testa nas versões limpa e com ruído)
  python inferencia.py --arquiteturas lstm --folds 1 2 3
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ============================================================
# CONFIGURAÇÕES
# ============================================================

# A pasta do projeto é a pasta onde este arquivo está.
PASTA_PROJETO = Path(__file__).resolve().parent
PASTA_DADOS = PASTA_PROJETO / "dados_por_pessoa"
PASTAS_RESULTADOS = {
    "mlp": PASTA_PROJETO / "resultados_mlp",
    "lstm": PASTA_PROJETO / "resultados_lstm",
}
PASTA_SAIDA = PASTA_PROJETO / "resultados_inferencia"

TIPOS_DADOS = ["limpo", "com_ruido"]
NUM_FOLDS = 12
INPUT_SIZE = 63
LIMIAR_PADRAO = 4        # L do pós-processamento (valor usado por Lima e Macedo)
MAX_REPETICOES = 2       # no máximo 2 letras iguais seguidas


# ============================================================
# MODELOS (mesma estrutura dos scripts de treino, para que os pesos encaixem)
# ============================================================

class MLPClassificador(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        return self.rede(x)


class LSTMClassificador(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.classificador = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        saida, _ = self.lstm(x)
        return self.classificador(saida)


# ============================================================
# CARREGAMENTO DE MODELO E DADOS
# ============================================================

def numero_para_classe(numero):
    """0..25 -> 'A'..'Z'; 26 -> '*'."""
    return "*" if numero == 26 else chr(ord("A") + numero)


def localizar_checkpoint(pasta_resultados, tipo_treino, fold):
    """Acha o .pth do fold. O nome é fold_XX_<treino>_<val>_<teste>_treino_<tipo>.pth."""
    pasta = pasta_resultados / "modelos" / tipo_treino
    candidatos = sorted(pasta.glob(f"fold_{fold:02d}_*_treino_{tipo_treino}.pth"))
    if not candidatos:
        return None
    if len(candidatos) > 1:
        nomes = ", ".join(c.name for c in candidatos)
        raise RuntimeError(f"Mais de um checkpoint para o fold {fold}: {nomes}")
    return candidatos[0]


def carregar_modelo(caminho, arquitetura, device):
    """Recria o modelo a partir dos metadados do checkpoint e carrega os pesos."""
    checkpoint = torch.load(caminho, map_location=device, weights_only=False)

    if arquitetura == "mlp":
        modelo = MLPClassificador(
            checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["num_classes"]
        )
    else:
        modelo = LSTMClassificador(
            checkpoint["input_size"], checkpoint["hidden_size"],
            checkpoint["num_layers"], checkpoint["num_classes"],
        )

    modelo.load_state_dict(checkpoint["state_dict"])
    modelo.to(device)
    modelo.eval()
    return modelo, checkpoint


def ler_coordenadas(arquivo_csv):
    """Lê as 63 coordenadas de um CSV (ignora 'frame' e 'timestamp_ms'), na ordem das linhas."""
    df = pd.read_csv(arquivo_csv)

    if "frame" not in df.columns or "timestamp_ms" not in df.columns:
        raise ValueError("faltam as colunas frame ou timestamp_ms")

    coordenadas = df.drop(columns=["frame", "timestamp_ms"]).to_numpy(dtype=np.float32)

    if coordenadas.shape[1] != INPUT_SIZE:
        raise ValueError(f"esperadas {INPUT_SIZE} coordenadas, encontradas {coordenadas.shape[1]}")
    if np.isnan(coordenadas).any():
        raise ValueError("existem NaN")

    return coordenadas


# ============================================================
# INFERÊNCIA
# ============================================================

@torch.no_grad()
def prever(modelo, arquitetura, coordenadas, device):
    """Retorna a classe prevista para cada linha do CSV, como uma string ('A', 'B', '*', ...)."""
    X = torch.from_numpy(coordenadas).to(device)

    if arquitetura == "mlp":
        # Cada linha (quadro) é classificada de forma independente.
        previsoes = modelo(X).argmax(dim=1)
    else:
        # O vídeo inteiro é uma única sequência [1 vídeo, T quadros, 63].
        # Sem preenchimento, pois só há um vídeo.
        previsoes = modelo(X.unsqueeze(0)).argmax(dim=2).squeeze(0)

    return "".join(numero_para_classe(int(c)) for c in previsoes.cpu())


# ============================================================
# PÓS-PROCESSAMENTO DETERMINÍSTICO (Lima e Macedo, etapas 1 e 2)
# ============================================================

def agrupar_trechos(sequencia):
    """'AAB**' -> [('A', 2), ('B', 1), ('*', 2)]  (trechos consecutivos de uma mesma classe)."""
    trechos = []
    for caractere in sequencia:
        if trechos and trechos[-1][0] == caractere:
            trechos[-1][1] += 1
        else:
            trechos.append([caractere, 1])
    return [(c, n) for c, n in trechos]


def filtrar_ruidos(sequencia, limiar, fundir=False):
    """
    Etapa 1: filtragem de ruídos.
      - Trechos (de letra ou de '*') com menos de `limiar` quadros são ruído e
        são ignorados.
      - Cada trecho de letra com pelo menos `limiar` quadros vira UMA letra.
      - Trechos de '*' com pelo menos `limiar` quadros são transições: não geram
        letra, mas separam letras iguais (permitem 'LL' em 'Ellen', por exemplo).
      - fundir=False (padrão, como em Lima e Macedo): se, ao ignorar um trecho
        curto, dois trechos válidos da MESMA classe ficam vizinhos, eles geram
        duas letras (depois a etapa 2 limita as repetições a 2).
        Com fundir=True eles seriam fundidos em um só.
    """
    validos = [(c, n) for c, n in agrupar_trechos(sequencia) if n >= limiar]

    if fundir:
        fundidos = []
        for classe, tamanho in validos:
            if fundidos and fundidos[-1][0] == classe:
                fundidos[-1] = (classe, fundidos[-1][1] + tamanho)
            else:
                fundidos.append((classe, tamanho))
        validos = fundidos

    return "".join(classe for classe, _ in validos if classe != "*")


def limitar_repeticoes(palavra, maximo=MAX_REPETICOES):
    """Etapa 2: no máximo `maximo` letras iguais seguidas ('BBB' -> 'BB')."""
    resultado = []
    for letra in palavra:
        if len(resultado) >= maximo and all(l == letra for l in resultado[-maximo:]):
            continue
        resultado.append(letra)
    return "".join(resultado)


def pos_processar(sequencia, limiar, fundir=False):
    return limitar_repeticoes(filtrar_ruidos(sequencia, limiar, fundir))


# ============================================================
# SELEÇÃO DOS VÍDEOS
# ============================================================

def numero_do_video(arquivo_csv):
    """'pessoa4video10-01.csv' -> 10 (ordem numérica, não alfabética)."""
    correspondencia = re.search(r"video(\d+)", arquivo_csv.stem)
    return int(correspondencia.group(1)) if correspondencia else 10**9


def selecionar_videos(arquivos_csv, videos_por_palavra):
    """
    Agrupa os CSVs por palavra (nome da pasta) e fica com os `videos_por_palavra`
    primeiros de cada palavra, em ordem numérica do vídeo. 0 = todos.
    """
    por_palavra = {}
    for arquivo in arquivos_csv:
        por_palavra.setdefault(arquivo.parent.name, []).append(arquivo)

    selecionados = []
    for palavra in sorted(por_palavra):
        videos = sorted(por_palavra[palavra], key=lambda a: (numero_do_video(a), a.name))
        selecionados.extend(videos if videos_por_palavra == 0 else videos[:videos_por_palavra])
    return selecionados


# ============================================================
# EXECUÇÃO
# ============================================================

def processar_combinacao(arquitetura, tipo_treino, folds, tipos_teste, limiar, fundir,
                         videos_por_palavra, device):
    """Roda os folds de uma combinação (arquitetura, tipo de treino) e grava os arquivos."""
    pasta_resultados = PASTAS_RESULTADOS[arquitetura]
    pasta_saida = PASTA_SAIDA / f"{arquitetura}_{tipo_treino}"
    pasta_saida.mkdir(parents=True, exist_ok=True)

    linhas_puras = {t: [] for t in tipos_teste}
    linhas_pos = {t: [] for t in tipos_teste}

    for fold in folds:
        caminho = localizar_checkpoint(pasta_resultados, tipo_treino, fold)
        if caminho is None:
            print(f"AVISO: checkpoint não encontrado ({arquitetura}, {tipo_treino}, fold {fold:02d})")
            continue

        modelo, checkpoint = carregar_modelo(caminho, arquitetura, device)
        pessoa_teste = checkpoint["teste"]

        # Conferências de segurança: o checkpoint deve ser do fold e do tipo esperados.
        assert checkpoint["fold"] == fold, f"{caminho.name}: fold diferente do esperado"
        assert checkpoint["tipo_treino"] == tipo_treino, f"{caminho.name}: tipo de treino diferente"

        for tipo_teste in tipos_teste:
            pasta_pessoa = PASTA_DADOS / tipo_teste / pessoa_teste
            if not pasta_pessoa.exists():
                raise FileNotFoundError(f"Pasta não encontrada: {pasta_pessoa}")

            arquivos_csv = selecionar_videos(sorted(pasta_pessoa.rglob("*.csv")), videos_por_palavra)
            print(f"[{arquitetura} | treino {tipo_treino} | fold {fold:02d} | teste {pessoa_teste} "
                  f"({tipo_teste})] {len(arquivos_csv)} vídeos")

            for arquivo_csv in arquivos_csv:
                nome = arquivo_csv.relative_to(PASTA_DADOS).as_posix()
                try:
                    coordenadas = ler_coordenadas(arquivo_csv)
                except ValueError as erro:
                    print(f"AVISO: {nome} ignorado ({erro})")
                    continue
                if len(coordenadas) == 0:
                    print(f"AVISO: {nome} ignorado (CSV sem linhas)")
                    continue

                sequencia = prever(modelo, arquitetura, coordenadas, device)
                palavra = pos_processar(sequencia, limiar, fundir)

                prefixo = f"{fold:02d}\t{pessoa_teste}\t{nome}\t"
                linhas_puras[tipo_teste].append(prefixo + sequencia)
                linhas_pos[tipo_teste].append(prefixo + palavra)

    sufixo_fusao = "_com_fusao" if fundir else ""
    for tipo_teste in tipos_teste:
        arq_puro = pasta_saida / f"inferencia_pura_teste_{tipo_teste}.txt"
        arq_pos = pasta_saida / f"pos_processamento_L{limiar}{sufixo_fusao}_teste_{tipo_teste}.txt"
        arq_puro.write_text("\n".join(linhas_puras[tipo_teste]) + "\n", encoding="utf-8")
        arq_pos.write_text("\n".join(linhas_pos[tipo_teste]) + "\n", encoding="utf-8")
        print(f"  gravado: {arq_puro.relative_to(PASTA_PROJETO)} ({len(linhas_puras[tipo_teste])} linhas)")
        print(f"  gravado: {arq_pos.relative_to(PASTA_PROJETO)}")


def parse_args():
    parser = argparse.ArgumentParser(description="Inferência e pós-processamento determinístico.")
    parser.add_argument("--limiar", type=int, default=LIMIAR_PADRAO,
                        help=f"L: nº mínimo de quadros para um trecho valer (padrão {LIMIAR_PADRAO}).")
    parser.add_argument("--tipo-teste", choices=TIPOS_DADOS + ["ambos"], default="com_ruido",
                        help="Versão dos dados da pessoa de teste usada na inferência (padrão: com_ruido).")
    parser.add_argument("--arquiteturas", nargs="+", choices=["mlp", "lstm"], default=["mlp", "lstm"])
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, NUM_FOLDS + 1),
                        default=list(range(1, NUM_FOLDS + 1)), metavar="N")
    parser.add_argument("--com-fusao", action="store_true",
                        help="Funde trechos da mesma letra separados por ruído curto "
                             "(variante; o padrão, como em Lima e Macedo, não funde).")
    parser.add_argument("--videos-por-palavra", type=int, default=1,
                        help="Quantos vídeos de cada palavra usar, do menor número para o maior "
                             "(padrão 1; 0 = todos).")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tipos_teste = TIPOS_DADOS if args.tipo_teste == "ambos" else [args.tipo_teste]

    print(f"Device: {device} | L = {args.limiar} | fusão de trechos: {args.com_fusao} "
          f"| vídeos por palavra: {args.videos_por_palavra or 'todos'} "
          f"| teste em: {', '.join(tipos_teste)}")

    for arquitetura in args.arquiteturas:
        for tipo_treino in TIPOS_DADOS:
            processar_combinacao(arquitetura, tipo_treino, args.folds, tipos_teste,
                                 args.limiar, args.com_fusao, args.videos_por_palavra, device)


if __name__ == "__main__":
    main()