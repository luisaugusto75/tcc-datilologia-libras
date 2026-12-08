"""
Para cada combinação arquitetura x tipo de treino, dá uma nota a cada fold
(número de palavras exatas após o pós-processamento, ignorando acento e
maiúsculas), escolhe o fold de maior nota (empate: o primeiro) e escreve uma
lista com as sequências desse fold.

Saída: pasta listas_llm/ com mlp-limpo.txt, mlp-com_ruido.txt,
lstm-limpo.txt e lstm-com_ruido.txt (uma sequência por linha).
"""
import unicodedata
from pathlib import Path

PASTA = Path(__file__).parent / "resultados_inferencia"
SAIDA = Path(__file__).parent / "listas_llm"
ARQUIVO = "pos_processamento_L4_teste_com_ruido.txt"


def norm(t):
    b = unicodedata.normalize("NFD", t)
    return "".join(c for c in b if unicodedata.category(c) != "Mn").casefold().strip()


SAIDA.mkdir(exist_ok=True)
for arq in ("mlp", "lstm"):
    for tt in ("limpo", "com_ruido"):
        folds = {}
        with open(PASTA / f"{arq}_{tt}" / ARQUIVO, encoding="utf-8") as f:
            for linha in f:
                linha = linha.rstrip("\n")
                if not linha:
                    continue
                p = linha.split("\t")
                while len(p) < 4:
                    p.append("")
                fold, _, caminho, seq = p[:4]
                esperada = Path(caminho.replace("\\", "/")).parent.name
                folds.setdefault(fold, []).append((seq, esperada))
        notas = {k: sum(norm(s) == norm(e) for s, e in v) for k, v in folds.items()}
        melhor = max(notas, key=lambda k: notas[k])      # empate: o primeiro
        print(f"{arq}-{tt}: " + ", ".join(f"fold {k}={n}" for k, n in notas.items())
              + f"  -> fold {melhor} ({notas[melhor]}/{len(folds[melhor])})")
        with open(SAIDA / f"{arq}-{tt}.txt", "w", encoding="utf-8") as f:
            for s, _ in folds[melhor]:
                f.write(s + "\n")
print(f"\nListas em {SAIDA}")
