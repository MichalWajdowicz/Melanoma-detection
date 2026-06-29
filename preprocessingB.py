import cv2
import numpy as np

def extract_lesion(image):
    """
    Segmentacja zmiany bez usuwania włosów i bez filtrów krawędzi:
    - LAB, kanał a* (lepszy kontrast dla brązowo-czerwonych zmian),
    - Otsu (z auto-odwróceniem, jeśli foreground jest za duży),
    - domknięcie morfologiczne + wypełnienie dziur,
    - wybór konturu wg score = area * solidity (eliminuje pierścienie/obręcze).
    Zwraca: (wycięte_znamię, maska_255, największy_kontur)
    """

    # --- 1) Konwersja do przestrzeni LAB i wybór kanału a*
    # Kanał a* odpowiada za różnicę między czerwienią a zielenią → lepszy kontrast dla znamion
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    _, a, _ = cv2.split(lab)
    # Dodatkowe wygładzenie (redukcja szumów i refleksów świetlnych)
    a_blur = cv2.GaussianBlur(a, (21, 21), 3)

    # --- 2) Progowanie Otsu na kanale a*
    # Automatyczne dobranie progu; używamy THRESH_BINARY
    _, mask = cv2.threshold(a_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Jeśli foreground (białe piksele) zajmuje zbyt dużą część obrazu (>60%),
    # odwracamy maskę (bo prawdopodobnie segmentacja się „odwróciła”)
    h, w = mask.shape
    if (mask > 0).sum() > 0.6 * h * w:
        mask = cv2.bitwise_not(mask)

    # --- 3) Domknięcie morfologiczne
    # Łączy przerwane fragmenty konturu (np. przez odblaski lub szum)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    # --- 4) Wyszukiwanie konturów i ranking
    # Wybór najlepszego kandydata na znamię na podstawie area*solidity
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Nie znaleziono żadnego konturu po progowaniu LAB a*.")

    # Minimalna powierzchnia: ok. 0.4% obrazu (eliminuje bardzo małe plamki)
    min_area = int(0.004 * h * w)
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        # Obliczenie convex hull i solidności
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull) + 1e-6
        solidity = float(area) / hull_area  # [0..1], niska dla pierścieni
        score = area * solidity             # ranking: duże i „pełne” kontury
        candidates.append((score, solidity, area, cnt))

    if not candidates:
        # fallback: największy kontur wg pola
        largest_contour = max(contours, key=cv2.contourArea)
    else:
        # wybór kandydata o największym score
        candidates.sort(key=lambda x: x[0], reverse=True)
        largest_contour = candidates[0][3]

    # --- 5) Wypełnienie dziur w masce
    # Tworzymy czystą maskę i rysujemy wybrany kontur jako wypełniony obszar
    lesion_mask = np.zeros_like(mask, dtype=np.uint8)
    cv2.drawContours(lesion_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

    # Dodatkowe domknięcie dla wygładzenia granicy
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    # --- 6) Wycięcie zmiany z oryginalnego obrazu
    extracted_lesion = cv2.bitwise_and(image, image, mask=lesion_mask)

    # Zwracamy:
    # - fragment obrazu ze zmianą (extracted_lesion),
    # - binarną maskę 255/0 (lesion_mask),
    # - kontur zmiany (largest_contour)
    return extracted_lesion, lesion_mask, largest_contour