# ATENÃO: Este foi usado em outra estutura e ajustes nas pastas de entrada e saída presicam ser feitos para funcionar, este código serve principalmente para consulta do que foi feito.



import cv2
import mediapipe as mp
import csv
from pathlib import Path


# ============================================================
# CONFIGURAÇÕES
# ============================================================

PASTA_ENTRADA = Path(
#    r"C:\Users\luis\Documents\TG\Videos compartilhados\Compartilhados do Professor\videos\videos"
    r"C:\Users\luis\Documents\TG\Videos compartilhados\Compartilhados do Professor\VideosLimpos\VideosLimpos"
)

PASTA_SAIDA = Path(
#    r"C:\Users\luis\Documents\TG\Vetores extraídos\Vídeos"
    r"C:\Users\luis\Documents\TG\Vetores extraídos\VideosLimpos"
)

CAMINHO_MODELO = Path(
    r"C:\Users\luis\Documents\TG\Teste trabalho 1\models\hand_landmarker.task"
)


# ============================================================
# CONFIGURAÇÃO DO MEDIAPIPE
# ============================================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


# ============================================================
# COLUNAS DO CSV
# ============================================================

colunas = ["frame", "timestamp_ms"]

for i in range(21):
    colunas.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ])


# ============================================================
# PROCESSAMENTO DE UM VÍDEO
# ============================================================

def processar_video(caminho_video, caminho_csv):

    video = None
    detector = None
    arquivo_csv = None

    try:

        print(f"\nProcessando: {caminho_video.name}")

        # ----------------------------------------------------
        # Abre o vídeo
        # ----------------------------------------------------

        video = cv2.VideoCapture(str(caminho_video))

        if not video.isOpened():
            raise RuntimeError("Não foi possível abrir o vídeo.")

        fps = video.get(cv2.CAP_PROP_FPS)
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0:
            raise RuntimeError(f"FPS inválido: {fps}")

        print(f"  FPS: {fps}")
        print(f"  Frames: {total_frames}")

        # ----------------------------------------------------
        # Cria um detector NOVO para este vídeo
        # ----------------------------------------------------

        opcoes = HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(CAMINHO_MODELO)
            ),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=1
        )

        detector = HandLandmarker.create_from_options(opcoes)

        # ----------------------------------------------------
        # Arquivo CSV temporário
        #
        # Só será renomeado para .csv se tudo terminar
        # corretamente.
        # ----------------------------------------------------

        caminho_temporario = caminho_csv.with_suffix(".tmp")

        arquivo_csv = open(
            caminho_temporario,
            "w",
            newline="",
            encoding="utf-8"
        )

        escritor = csv.writer(arquivo_csv)

        escritor.writerow(colunas)

        # ----------------------------------------------------
        # Contadores
        # ----------------------------------------------------

        frame_index = 0
        frames_com_mao = 0
        frames_sem_mao = 0
        vetores_extraidos = 0

        # ----------------------------------------------------
        # Processamento dos frames
        # ----------------------------------------------------

        while True:

            sucesso, frame = video.read()

            if not sucesso:
                break

            # -----------------------------------------------
            # Converte BGR -> RGB
            # -----------------------------------------------

            frame_rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # -----------------------------------------------
            # Cria objeto MediaPipe
            # -----------------------------------------------

            imagem = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=frame_rgb
            )

            # -----------------------------------------------
            # Calcula timestamp usando o número do frame
            #
            # Isso garante uma sequência crescente:
            #
            # frame 0 -> 0 ms
            # frame 1 -> 16 ms
            # frame 2 -> 33 ms
            # ...
            # -----------------------------------------------

            timestamp_ms = int(
                frame_index * 1000 / fps
            )

            # -----------------------------------------------
            # Executa o MediaPipe
            # -----------------------------------------------

            resultado = detector.detect_for_video(
                imagem,
                timestamp_ms
            )

            # -----------------------------------------------
            # Verifica se encontrou uma mão
            # -----------------------------------------------

            if resultado.hand_world_landmarks:

                mao = resultado.hand_world_landmarks[0]

                valores = []

                for landmark in mao:
                    valores.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                escritor.writerow([
                    frame_index,
                    timestamp_ms,
                    *valores
                ])

                frames_com_mao += 1
                vetores_extraidos += 1

            else:

                frames_sem_mao += 1

            frame_index += 1

        # ----------------------------------------------------
        # Fecha CSV antes de renomear
        # ----------------------------------------------------

        arquivo_csv.close()
        arquivo_csv = None

        # ----------------------------------------------------
        # Fecha detector
        # ----------------------------------------------------

        detector.close()
        detector = None

        # ----------------------------------------------------
        # Fecha vídeo
        # ----------------------------------------------------

        video.release()
        video = None

        # ----------------------------------------------------
        # Renomeia o arquivo temporário para .csv
        #
        # Isso significa que um CSV só aparece como resultado
        # final se o processamento terminou corretamente.
        # ----------------------------------------------------

        if caminho_csv.exists():
            caminho_csv.unlink()

        caminho_temporario.rename(caminho_csv)

        # ----------------------------------------------------
        # Resultado
        # ----------------------------------------------------

        print(f"  Frames processados: {frame_index}")
        print(f"  Frames com mão:     {frames_com_mao}")
        print(f"  Frames sem mão:     {frames_sem_mao}")
        print(f"  Vetores extraídos:  {vetores_extraidos}")
        print(f"  Arquivo salvo em:   {caminho_csv}")

        return True, None

    except Exception as erro:

        # ----------------------------------------------------
        # Se algo deu errado, tenta limpar os recursos
        # ----------------------------------------------------

        if arquivo_csv is not None:
            try:
                arquivo_csv.close()
            except Exception:
                pass

        if detector is not None:
            try:
                detector.close()
            except Exception:
                pass

        if video is not None:
            try:
                video.release()
            except Exception:
                pass

        # ----------------------------------------------------
        # Remove arquivo temporário incompleto
        # ----------------------------------------------------

        caminho_temporario = caminho_csv.with_suffix(".tmp")

        if caminho_temporario.exists():
            try:
                caminho_temporario.unlink()
            except Exception:
                pass

        # ----------------------------------------------------
        # Retorna erro sem interromper os outros vídeos
        # ----------------------------------------------------

        mensagem = f"{type(erro).__name__}: {erro}"

        print(f"  ERRO: {mensagem}")

        return False, mensagem


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main():

    print("=" * 60)
    print("EXTRAÇÃO DE VETORES - MEDIA PIPE")
    print("=" * 60)

    # --------------------------------------------------------
    # Verificações iniciais
    # --------------------------------------------------------

    if not PASTA_ENTRADA.exists():
        print("\nERRO:")
        print(f"Pasta de entrada não encontrada:")
        print(PASTA_ENTRADA)
        return

    if not CAMINHO_MODELO.exists():
        print("\nERRO:")
        print(f"Modelo não encontrado:")
        print(CAMINHO_MODELO)
        return

    # Cria pasta de saída
    PASTA_SAIDA.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Localiza as pastas
    # --------------------------------------------------------

    pastas = [
        pasta
        for pasta in PASTA_ENTRADA.iterdir()
        if pasta.is_dir()
    ]

    # Ordenação numérica
    pastas.sort(
        key=lambda pasta: (
            int(pasta.name)
            if pasta.name.isdigit()
            else float("inf")
        )
    )

    print(f"Pastas encontradas: {len(pastas)}")

    # --------------------------------------------------------
    # Contadores gerais
    # --------------------------------------------------------

    total_videos = 0
    videos_sucesso = 0
    videos_erro = 0

    erros = []

    # ========================================================
    # PROCESSA CADA PASTA
    # ========================================================

    for pasta in pastas:

        print("\n" + "-" * 60)
        print(f"Pasta: {pasta.name}")

        videos = sorted(
            pasta.glob("*.mp4"),
            key=lambda arquivo: arquivo.name.lower()
        )

        print(f"Vídeos encontrados: {len(videos)}")

        # ----------------------------------------------------
        # Cria pasta correspondente na saída
        # ----------------------------------------------------

        pasta_saida = PASTA_SAIDA / pasta.name

        pasta_saida.mkdir(
            parents=True,
            exist_ok=True
        )

        # ----------------------------------------------------
        # Processa vídeos
        # ----------------------------------------------------

        for caminho_video in videos:

            total_videos += 1

            caminho_csv = pasta_saida / (
                caminho_video.stem + ".csv"
            )

            sucesso, erro = processar_video(
                caminho_video,
                caminho_csv
            )

            if sucesso:

                videos_sucesso += 1

            else:

                videos_erro += 1

                erros.append({
                    "pasta": pasta.name,
                    "video": caminho_video.name,
                    "erro": erro
                })

    # ========================================================
    # RELATÓRIO FINAL
    # ========================================================

    print("\n")
    print("=" * 60)
    print("EXTRAÇÃO FINALIZADA")
    print("=" * 60)

    print(f"Total de vídeos:       {total_videos}")
    print(f"Vídeos processados:    {videos_sucesso}")
    print(f"Vídeos com erro:       {videos_erro}")

    # --------------------------------------------------------
    # Lista os erros
    # --------------------------------------------------------

    if erros:

        print("\n" + "-" * 60)
        print("VÍDEOS QUE APRESENTARAM ERRO")
        print("-" * 60)

        for item in erros:

            print(
                f"\nPasta: {item['pasta']}"
            )

            print(
                f"Vídeo: {item['video']}"
            )

            print(
                f"Erro:  {item['erro']}"
            )

    else:

        print("\nNenhum vídeo apresentou erro.")

    print("\n" + "=" * 60)
    print("FIM")
    print("=" * 60)


# ============================================================
# EXECUÇÃO
# ============================================================

if __name__ == "__main__":
    main()