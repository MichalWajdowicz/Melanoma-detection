import math
import cv2
import numpy as np

def find_largest_contour(mask):
    """
    Zwraca największy kontur z binarnej maski (0/255).
    Podnosi ValueError, gdy nie znaleziono żadnych konturów.
    """
    # Szukamy tylko konturów zewnętrznych na masce typu uint8
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Brak konturów na masce.")
    # Największy po polu
    largest = max(contours, key=cv2.contourArea)
    return largest

def find_lesion_center(mask):
    """
    Zwraca współrzędne (cX, cY) środka ciężkości maski.
    Jeśli m00==0 (pusta maska), zwraca środek obrazu.
    """
    # Momenty geometryczne maski binarnej (1 w obszarze zmiany, 0 poza)
    M = cv2.moments((mask > 0).astype(np.uint8))
    if M['m00'] == 0:
        # Rezerwowe: środek obrazu
        h, w = mask.shape
        return w // 2, h // 2
    cX = int(M['m10'] / M['m00'])
    cY = int(M['m01'] / M['m00'])
    return cX, cY

def line_segment_intersection(p1, p2, p3, p4):
    """
    Oblicza punkt przecięcia dwóch odcinków p1–p2 oraz p3–p4.
    Zwraca (x, y) lub None, gdy brak przecięcia w odcinku (nie tylko na liniach).
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4

    # Wspólny mianownik równania przecięcia
    denom = (y4 - y3) * (x2 - x1) - (x4 - x3) * (y2 - y1)
    if denom == 0:
        # Odcinki równoległe lub współliniowe
        return None

    # Parametry odcinków w postaci parametrycznej (ua, ub)
    ua = ((x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)) / denom
    ub = ((x2 - x1) * (y1 - y3) - (y2 - y1) * (x1 - x3)) / denom

    # Przecięcie leży na obu odcinkach, jeśli 0 <= u <= 1
    if 0 <= ua <= 1 and 0 <= ub <= 1:
        x = x1 + ua * (x2 - x1)
        y = y1 + ua * (y2 - y1)
        return (x, y)
    return None

def ray_polygon_intersection(center, angle_deg, contour):
    """
    Przecięcie promienia (start: center, kierunek angle_deg) z wielokątem (konturem).
    Zwraca minimalną odległość od center do najbliższego przecięcia, albo None.
    """
    cx, cy = center
    angle = math.radians(angle_deg)
    dx = math.cos(angle)
    dy = math.sin(angle)

    # Punkt "daleko w kierunku promienia" — tworzymy półprostą center -> p_end
    p_end = (cx + 10000 * dx, cy + 10000 * dy)

    # Kontur jako lista punktów (N,2)
    pts = contour.reshape(-1, 2)
    n = len(pts)
    intersections = []

    # Iterujemy po krawędziach wielokąta: (p1,p2)
    for i in range(n):
        p1 = (pts[i][0], pts[i][1])
        p2 = (pts[(i + 1) % n][0], pts[(i + 1) % n][1])

        # Szukamy przecięcia półprostej (center->p_end) z krawędzią (p1->p2)
        inter = line_segment_intersection(center, p_end, p1, p2)
        if inter is not None:
            # Wektor center->inter
            dist_vec = (inter[0] - cx, inter[1] - cy)
            # Warunek: punkt musi leżeć w "dodatnim" kierunku promienia
            if dx * dist_vec[0] + dy * dist_vec[1] > 0:
                dist = math.sqrt(dist_vec[0] ** 2 + dist_vec[1] ** 2)
                intersections.append(dist)

    # Najbliższe przecięcie (oczekiwane dla poprawnej maski)
    if intersections:
        return min(intersections)
    return None

def calculate_radii(mask, cX, cY):
    """
    Dla kątów 0..359° liczy długość promienia od (cX,cY) do konturu.
    Zwraca listę radii, gdzie radii[angle] to odległość w pikselach.
    """
    contour = find_largest_contour(mask)
    center = (cX, cY)
    radii = []
    for angle in range(360):
        dist = ray_polygon_intersection(center, angle, contour)
        if dist is not None:
            radii.append(dist)
        else:
            # Gdy wyjątkowo brak przecięcia — 0 (lub można wstawić np. NaN)
            radii.append(0)
    return radii

def SFA_for_axis(radii, alpha):
    """
    Wartość SFA dla osi o kącie alpha (0..179).
    Definicja: średnia z 179 par promieni (alpha+β, alpha-β), β=1..179.
    Miara podobieństwa: min(d1,d2)/max(d1,d2) dla d1>0 i d2>0.
    Zwraca wartość w [0,1], gdzie 1 oznacza pełną symetrię względem osi alpha.
    """
    sfa = 0.0
    # β od 1 do 179 — pomijamy β=0 (promień leżący dokładnie na osi)
    for beta in range(1, 180):
        angle1 = (alpha + beta) % 360
        angle2 = (alpha - beta) % 360
        d1 = radii[angle1]
        d2 = radii[angle2]
        if d1 > 0 and d2 > 0:
            bigger = max(d1, d2)
            smaller = min(d1, d2)
            ratio = smaller / bigger
            sfa += ratio
    # Uśrednienie
    sfa = sfa / 179.0
    return sfa

def compute_line_endpoints(image, center, angle):
    """
    Wyznacza dwa punkty przecięcia linii (przechodzącej przez center pod kątem angle)
    z krawędziami obrazu, aby można było narysować pełną oś przez cały kadr.

    Specjalne przypadki dla kątów 0/90/180/270° – unikamy błędów numerycznych.
    Zwraca krotkę (pt1, pt2) w układzie pikselowym obrazu.
    """
    h, w = image.shape[:2]
    cX, cY = center
    angle = angle % 360
    epsilon = 1e-6

    # Linie poziome (0°/180°)
    if abs(angle - 0) < epsilon or abs(angle - 360) < epsilon or abs(angle - 180) < epsilon:
        pt1 = (0, cY)
        pt2 = (w - 1, cY)
        return pt1, pt2
    # Linie pionowe (90°/270°)
    if abs(angle - 90) < epsilon or abs(angle - 270) < epsilon:
        pt1 = (cX, 0)
        pt2 = (cX, h - 1)
        return pt1, pt2

    # Ogólny przypadek
    angle_rad = math.radians(angle)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    ts = []  # parametry t dla punktów przecięcia

    # Krawędź lewa (x=0)
    if abs(cos_a) > epsilon:
        t = (0 - cX) / cos_a
        y = cY + t * sin_a
        if 0 <= y < h:
            ts.append(t)

    # Krawędź prawa (x=w-1)
    if abs(cos_a) > epsilon:
        t = (w - 1 - cX) / cos_a
        y = cY + t * sin_a
        if 0 <= y < h:
            ts.append(t)

    # Krawędź górna (y=0)
    if abs(sin_a) > epsilon:
        t = (0 - cY) / sin_a
        x = cX + t * cos_a
        if 0 <= x < w:
            ts.append(t)

    # Krawędź dolna (y=h-1)
    if abs(sin_a) > epsilon:
        t = (h - 1 - cY) / sin_a
        x = cX + t * cos_a
        if 0 <= x < w:
            ts.append(t)

    if not ts:
        # Skrajnie rzadkie – zwracamy środek, żeby nie rzucać błędu w rysowaniu
        return center, center

    # Najdalsze punkty w obie strony
    t_min = min(ts)
    t_max = max(ts)
    pt1 = (int(round(cX + t_min * cos_a)), int(round(cY + t_min * sin_a)))
    pt2 = (int(round(cX + t_max * cos_a)), int(round(cY + t_max * sin_a)))
    return pt1, pt2

def draw_symmetry_axes(image, center, symmetry_axes, output_path, color=(0, 255, 0), thickness=10):
    """
    Rysuje jedną lub dwie osie (kąty w stopniach) przechodzące przez center na pełną szer./wys. obrazu.
    - symmetry_axes: liczba (jedna oś) albo sekwencja liczb (dwie osie). None -> brak rysowania.
    Zapisuje obraz z osiami pod output_path.
    """
    output_image = image.copy()

    # Jeżeli nie wykryto osi, zapisz oryginał i zakończ
    if symmetry_axes is None:
        cv2.imwrite(output_path, output_image)
        return

    # Ujednolicenie: zawsze iterujemy po liście kątów
    if isinstance(symmetry_axes, (int, float)):
        axes = [symmetry_axes]
    elif isinstance(symmetry_axes, (tuple, list)):
        axes = list(symmetry_axes)
    else:
        raise ValueError("Nieprawidłowy format symmetry_axes – oczekiwany int/float/tuple/list.")

    # Rysowanie każdej osi
    for angle in axes:
        pt1, pt2 = compute_line_endpoints(image, center, angle)
        print(f"Rysowana oś dla kąta {angle}: punkty {pt1} i {pt2}")
        cv2.line(output_image, pt1, pt2, color, thickness)

    cv2.imwrite(output_path, output_image)

def assess_asymmetry(mask, cX, cY, threshold=0.8, debug=False, image=None, output_path="debug_image.png"):
    """
    Ocena asymetrii wg SFA:
      1) Wylicz promienie radii[0..359].
      2) Dla osi α=0..179 oblicz SFA(α) jako średnią podobieństw par (α+β, α-β), β=1..179.
      3) Znajdź α o najwyższym SFA. Jeśli SFA>threshold → kandydat na oś.
      4) Sprawdź oś prostopadłą (α+90 mod 180). Jeśli i ona > threshold → symetria 2-osiowa (typ=0).
         W przeciwnym razie jedna oś (typ=1). Gdy żadna nie przekracza threshold → brak (typ=2).

    Zwraca krotkę: (asymmetry_type, symmetry_axes)
      - asymmetry_type: 0 (2-osiowa), 1 (1-osiowa), 2 (brak osi)
      - symmetry_axes:   kąt (float/int) lub (kąt1, kąt2) albo None

    Jeśli debug=True i podano 'image', zapisuje podgląd z osiami do output_path.
    """
    # 1) Promienie dla kątów 0..359°
    radii = calculate_radii(mask, cX, cY)

    # 2) Szukamy osi α z maksymalnym SFA
    best_alpha = None
    best_sfa = -1.0
    for alpha in range(180):
        sfa = SFA_for_axis(radii, alpha)
        if sfa > best_sfa:
            best_sfa = sfa
            best_alpha = alpha

    # 3) Decyzja progowa: czy mamy co najmniej jedną oś?
    if best_sfa < threshold:
        symmetry_axes = None
        asymmetry_type = 2  # brak osi ponad progiem
    else:
        # 4) Sprawdź oś prostopadłą (mod 180 bo oś α i α+180 to ta sama oś)
        perpendicular_axis = (best_alpha + 90) % 180
        sfa_perp = SFA_for_axis(radii, perpendicular_axis)

        if sfa_perp > threshold:
            # Symetria dwukierunkowa
            asymmetry_type = 0
            symmetry_axes = (best_alpha, perpendicular_axis)
        else:
            # Tylko jedna oś powyżej progu
            asymmetry_type = 1
            symmetry_axes = best_alpha

    # (Opcjonalnie) rysujemy osie na obrazie źródłowym
    if debug and image is not None:
        draw_symmetry_axes(image, (cX, cY), symmetry_axes, output_path)

    return asymmetry_type, symmetry_axes