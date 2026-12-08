"""Aplica o uso do arquivo deslocamentos_com_ruido.csv em mlp.py / lstm.py.

Uso:  python aplicar_deslocamento.py mlp.py lstm.py
Cria uma cópia de segurança (<arquivo>.bak) e falha sem alterar nada se algum
trecho esperado não for encontrado (por exemplo, se o arquivo foi modificado).
"""
import sys
from pathlib import Path

EDITS = [
# 1) constantes + leitura do arquivo de deslocamentos
('PASTA_DADOS = PASTA_PROJETO / "dados_por_pessoa"\n',
 'PASTA_DADOS = PASTA_PROJETO / "dados_por_pessoa"\n'
 'ARQUIVO_DESLOCAMENTOS = PASTA_PROJETO / "deslocamentos_com_ruido.csv"\n'),

# 2) alinhamento: aceita deslocamento estimado
('def alinhar_csv_txt(frames, labels):\n',
 'DESLOCAMENTOS = None  # carregado sob demanda\n\n\n'
 'def obter_deslocamentos():\n'
 '    """Dicionário {"D/Amanda/pessoa4video1-01": deslocamento} dos vídeos confiáveis.\n\n'
 '    deslocamento = quadro do CSV que corresponde ao label de índice 0 do TXT.\n'
 '    """\n'
 '    global DESLOCAMENTOS\n'
 '    if DESLOCAMENTOS is None:\n'
 '        df = pd.read_csv(ARQUIVO_DESLOCAMENTOS)\n'
 '        df = df[df["confiavel"] == "sim"]\n'
 '        DESLOCAMENTOS = dict(zip(df["arquivo"], df["deslocamento"].astype(int)))\n'
 '    return DESLOCAMENTOS\n\n\n'
 'def alinhar_csv_txt(frames, labels, deslocamento=None):\n'),

('    primeiro_frame = min(frames)\n'
 '    absoluto = testar_alinhamento(frames, labels, primeiro_frame, "absoluto")\n',
 '    primeiro_frame = min(frames)\n\n'
 '    if deslocamento is not None:\n'
 '        # índice do label = frame - deslocamento (estimado por vídeo)\n'
 '        associacoes = []\n'
 '        for indice_csv, frame in enumerate(frames):\n'
 '            indice_label = frame - deslocamento\n'
 '            if 0 <= indice_label < len(labels) and label_valido(labels[indice_label]):\n'
 '                associacoes.append((indice_csv, indice_label, labels[indice_label]))\n'
 '        return {\n'
 '            "modo": "deslocamento",\n'
 '            "associacoes": associacoes,\n'
 '            "validos_absoluto": 0,\n'
 '            "validos_relativo": 0,\n'
 '            "primeiro_frame": primeiro_frame,\n'
 '        }\n\n'
 '    absoluto = testar_alinhamento(frames, labels, primeiro_frame, "absoluto")\n'),

# 3) carregar_video: usa o deslocamento nos vídeos com_ruido
('    resultado = alinhar_csv_txt(frames, labels)\n',
 '    deslocamento = None\n'
 '    if tipo_dados == "com_ruido":\n'
 '        chave = arquivo_csv.relative_to(PASTA_DADOS / tipo_dados).with_suffix("").as_posix()\n'
 '        deslocamento = obter_deslocamentos().get(chave)\n'
 '        if deslocamento is None:\n'
 '            print(f"AVISO: sem deslocamento confiável, vídeo ignorado: {chave}")\n'
 '            return None\n'
 '    resultado = alinhar_csv_txt(frames, labels, deslocamento)\n'),

# 4) contagem de modos
('    contagem_modo = {"absoluto": 0, "relativo": 0}\n',
 '    contagem_modo = {"absoluto": 0, "relativo": 0, "deslocamento": 0}\n'),
('    print(f"Alinhamento relativo: {contagem_modo[\'relativo\']} vídeos")\n',
 '    print(f"Alinhamento relativo: {contagem_modo[\'relativo\']} vídeos")\n'
 '    print(f"Alinhamento por deslocamento estimado: {contagem_modo[\'deslocamento\']} vídeos")\n'),
]

def main(caminhos):
    novos = {}
    for c in caminhos:
        p = Path(c)
        texto = p.read_text(encoding="utf-8")
        if "obter_deslocamentos" in texto:
            print(f"{p}: já aplicado, ignorado."); continue
        for antigo, novo in EDITS:
            if texto.count(antigo) != 1:
                sys.exit(f"{p}: trecho esperado não encontrado (ou repetido):\n{antigo!r}\nNada foi alterado.")
            texto = texto.replace(antigo, novo)
        novos[p] = texto
    for p, texto in novos.items():
        p.with_name(p.name + ".bak").write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
        p.write_text(texto, encoding="utf-8")
        print(f"{p}: ok (cópia em {p.name}.bak)")

if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    main(sys.argv[1:])
