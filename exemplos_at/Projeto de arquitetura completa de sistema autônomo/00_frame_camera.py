import cv2

# Inicializa a câmera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise SystemExit("Não foi possível abrir a câmera.")

print("Pressione ESPAÇO para capturar a imagem.")
print("Pressione ESC para sair.")

while True:
    ret, frame = camera.read()

    if not ret:
        print("Erro ao capturar imagem.")
        break

    cv2.imshow("Camera", frame)

    tecla = cv2.waitKey(1) & 0xFF

    # ESPAÇO: captura e salva a imagem
    if tecla == 32:
        cv2.imwrite("frame_camera.png", frame)
        print("Imagem salva: frame_camera.png")
        break

    # ESC: encerra sem salvar
    if tecla == 27:
        break

camera.release()
cv2.destroyAllWindows()