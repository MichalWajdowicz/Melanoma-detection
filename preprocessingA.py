import cv2
import numpy as np

def extract_lesion(image):
    # Konwersja obrazu wejściowego do skali szarości
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Wygładzenie obrazu filtrem Gaussa w celu redukcji szumów
    blurred = cv2.GaussianBlur(gray, (5, 5), 3)

    # Progowanie metodą Otsu (odwrócone, tło białe, zmiana czarna)
    _, thresh = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Wyszukiwanie wszystkich konturów na obrazie progowanym
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Obliczenie minimalnego pola konturu (0.5% powierzchni obrazu)
    h, w = thresh.shape
    min_area = int(0.005 * h * w)

    # Usuwanie zbyt małych konturów (np. włosy, zakłócenia)
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            cv2.drawContours(thresh, [contour], -1, 0, -1)  # wypełnij czernią

    # Ponowne wyszukanie konturów po odfiltrowaniu drobnych
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # Jeśli znaleziono więcej niż jeden kontur:
    # usuwamy te, które dotykają krawędzi obrazu
    if len(contours) > 1:
        h, w = thresh.shape
        valid_contours = []
        for contour in contours:
            for point in contour:
                x, y = point[0]
                if x <= 0 or y <= 0 or x >= w - 1 or y >= h - 1:
                    # kontur dotyka brzegu → odrzucamy
                    break
            else:
                # kontur wewnętrzny (nie dotyka krawędzi)
                valid_contours.append(contour)
    else:
        valid_contours = contours

    # Wybór największego konturu (prawdopodobnie znamię)
    if valid_contours:
        largest_contour = max(valid_contours, key=cv2.contourArea)
    else:
        raise ValueError("Nie znaleziono odpowiedniego konturu dla znamienia.")

    # Tworzenie binarnej maski na podstawie największego konturu
    lesion_mask = np.zeros_like(gray)
    cv2.drawContours(lesion_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

    # Operacje morfologiczne dla wygładzenia i usunięcia drobnych artefaktów
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    # Domknięcie (zamyka małe dziury w obrębie znamienia)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    # Otwarcie (usuwa małe zakłócenia poza znamieniem)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN,  kernel_open,  iterations=1)

    # Wyodrębnienie znamienia z oryginalnego obrazu przy użyciu maski
    extracted_lesion = cv2.bitwise_and(image, image, mask=lesion_mask)

    # Zwracamy:
    # - wycięte znamię,
    # - binarną maskę znamienia,
    # - największy kontur (przydatny do dalszej analizy)
    return extracted_lesion, lesion_mask, largest_contour