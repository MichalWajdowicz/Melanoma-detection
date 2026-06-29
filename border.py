import numpy as np
import cv2
from scipy.stats import linregress

# --- center helper (fallback) ---
def _fallback_center(mask: np.ndarray):
    # Prosty sposób wyznaczenia środka zmiany:
    # bierzemy średnią współrzędnych pikseli >0 w masce.
    # Jeśli maska jest pusta → zwracamy środek obrazu.
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return mask.shape[1] // 2, mask.shape[0] // 2
    return int(xs.mean()), int(ys.mean())

# Próba importu gotowej funkcji z asymetria; jeśli się nie uda, fallback.
try:
    import asymetria
    def find_lesion_center(mask: np.ndarray):
        return asymetria.find_lesion_center(mask)
except Exception:
    def find_lesion_center(mask: np.ndarray):
        return _fallback_center(mask)

# --- utils ---
def _ensure_binary(mask: np.ndarray) -> np.ndarray:
    # Upewnia się, że maska jest typu uint8 i binarna (0/255).
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    if mask.max() <= 1:
        # Zamiana {0,1} → {0,255}
        mask = (mask > 0).astype(np.uint8) * 255
    else:
        # Normalne progowanie
        _, mask = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY)
    return mask

def divide_into_octal_parts(mask: np.ndarray, cX: int, cY: int, debug_image=None):
    # Dzieli maskę na 8 sektorów kątowych względem środka (cX,cY).
    # Zwraca listę 8 masek sektorów (każda jako obraz 0/255).
    mask = _ensure_binary(mask)
    h, w = mask.shape
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        # Jeśli maska pusta → zwracamy 8 pustych masek
        return [np.zeros_like(mask, dtype=np.uint8) for _ in range(8)]

    # Kąt każdego piksela względem środka
    ang = np.arctan2(ys - cY, xs - cX)
    ang[ang < 0] += 2 * np.pi
    # Przypisanie do sektorów 0..7
    sector_idx = np.floor(ang / (2 * np.pi) * 8).astype(int)
    sector_idx = np.clip(sector_idx, 0, 7)

    # Tworzymy 8 masek sektorów
    sectors = [np.zeros((h, w), dtype=np.uint8) for _ in range(8)]
    for s in range(8):
        sel = (sector_idx == s)
        sectors[s][ys[sel], xs[sel]] = 255

    # Debug: rysowanie granic sektorów
    if debug_image is not None:
        r = int(1.5 * max(h, w))
        for i in range(8):
            angle = i * (2 * np.pi / 8.0)
            x_end = int(cX + r * np.cos(angle))
            y_end = int(cY + r * np.sin(angle))
            cv2.line(debug_image, (cX, cY), (x_end, y_end), (0, 0, 255), 1, cv2.LINE_AA)
    return sectors

def _border_from_mask(m: np.ndarray, use_canny: bool, kernel=None):
    # Tworzy obrys krawędzi z maski.
    # use_canny=True → detekcja Canny,
    # use_canny=False → morfologiczny gradient (ciągły obrys).
    m = _ensure_binary(m)
    if kernel is None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if use_canny:
        b = cv2.Canny(m, 0, 1)
        _, b = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY)
    else:
        b = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, kernel)
    return b

# --- główna analiza jednego sektora (bez hybrydy – tylko slope) ---
def analyze_transition_perpendicular(
    region_mask,
    image,
    threshold,
    line_length=20,
    target_samples_per_sector=30,   # adaptacyjne rozrzedzanie próbek
    debug_image=None,
    lesion_mask=None,
    line_thickness=2,
    use_canny=False,                # alternatywa dla gradientu morf.
    dilate_region_iters=1,          # poszerzenie regionu
    draw_full_profile=False,
    draw_sector_contour=False,
    return_counts=False
):
    # Analizuje ostrość granicy w danym sektorze.
    # Opiera się na próbkach intensywności wzdłuż normalnych do krawędzi
    # i ocenie nachylenia regresji liniowej (slope).
    assert lesion_mask is not None, "Podaj pełną maskę zmiany (lesion_mask)."
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    # Obrys całej zmiany
    border_mask = _border_from_mask(lesion_mask, use_canny=use_canny, kernel=kernel)

    # Poszerzamy region, żeby złapać granicę na łączeniach
    region_mask = _ensure_binary(region_mask)
    if dilate_region_iters > 0:
        region_mask = cv2.dilate(region_mask, kernel, iterations=int(dilate_region_iters))

    # Obrys w danym sektorze
    region_border = cv2.bitwise_and(border_mask, region_mask)

    # Kontury obrysu w sektorze
    contours, _ = cv2.findContours(region_border, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return (False, 0, 0) if return_counts else False

    # Wszystkie punkty konturu w sektorze
    all_pts = np.vstack([c.reshape(-1, 2) for c in contours])  # (N,2)
    n = len(all_pts)
    if n == 0:
        return (False, 0, 0) if return_counts else False

    # Szarość + wygładzenie
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    H, W = gray.shape
    half_len = max(int(line_length // 2), 1)

    # Krok próbkowania po konturze
    step = max(1, n // int(max(1, target_samples_per_sector)))

    sharp_count = 0
    total_count = 0

    # Debug: rysowanie konturu sektora
    if debug_image is not None and draw_sector_contour:
        cv2.drawContours(debug_image, contours, -1, (255, 0, 0), 1)

    # Iteracja po próbkach konturu
    for i in range(0, n, step):
        x, y = int(all_pts[i, 0]), int(all_pts[i, 1])

        # Normalna z gradientu; jeśli brak gradientu → z geometrii stycznej
        gx, gy = float(grad_x[y, x]), float(grad_y[y, x])
        norm = np.hypot(gx, gy)
        if norm < 1e-6:
            prev_pt = all_pts[i - step] if i - step >= 0 else all_pts[(i - step) % n]
            next_idx = min(i + step, n - 1)
            next_pt = all_pts[next_idx]
            tx, ty = float(next_pt[0] - prev_pt[0]), float(next_pt[1] - prev_pt[1])
            nx, ny = -ty, tx
            nlen = np.hypot(nx, ny)
            if nlen < 1e-6:
                continue
            nx, ny = nx / nlen, ny / nlen
        else:
            nx, ny = gx / norm, gy / norm

        # Sprawdzenie, czy wektor wskazuje na zewnątrz zmiany
        tx, ty = int(round(x + nx)), int(round(y + ny))
        if 0 <= tx < W and 0 <= ty < H and lesion_mask[ty, tx] > 0:
            nx, ny = -nx, -ny

        # Profil intensywności wzdłuż normalnej
        offsets = np.arange(-half_len, half_len + 1, 1, dtype=np.float32)
        xs = (x + offsets * nx).astype(np.float32).reshape(-1, 1)
        ys = (y + offsets * ny).astype(np.float32).reshape(-1, 1)
        samples = cv2.remap(gray, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).flatten()

        # Ocena nachylenia (slope)
        if samples.size > 2:
            x_vals = np.arange(samples.size, dtype=np.float32)
            slope, _, _, _, _ = linregress(x_vals, samples)
            is_sharp = abs(slope) > threshold
            sharp_count += int(is_sharp)
            total_count += 1

            # Debug: rysowanie linii pomiarowej (zielona=ostra, żółta=nieostra)
            if debug_image is not None:
                if draw_full_profile:
                    x0, y0 = int(round(xs[0, 0])), int(round(ys[0, 0]))
                else:
                    zero_idx = int(np.where(offsets >= 0)[0][0])
                    x0, y0 = int(round(xs[zero_idx, 0])), int(round(ys[zero_idx, 0]))
                x1, y1 = int(round(xs[-1, 0])), int(round(ys[-1, 0]))
                color = (0, 255, 0) if is_sharp else (0, 255, 255)
                cv2.line(debug_image, (x0, y0), (x1, y1), color, line_thickness, cv2.LINE_AA)

    # Minimalna liczba próbek, żeby uznać decyzję za wiarygodną
    min_needed = max(4, n // 14)
    if total_count < min_needed:
        return (False, sharp_count, total_count) if return_counts else False

    # Ostateczna decyzja: większość musi być "ostra"
    res = sharp_count > (total_count / 2)
    return (res, sharp_count, total_count) if return_counts else res

def estimate_border_character(
    image,
    mask,
    threshold=0.8,                 # próg dla |slope|
    debug=False,
    line_length=10,
    target_samples_per_sector=40,
    use_canny=True,
    dilate_region_iters=2,
    draw_full_profile=False,
    draw_sector_contour=True,
    debug_output_path="debug_image_border.png",
    print_sector_stats=False
):
    """
    Estymacja kryterium B (Border) z reguły ABCD.
    Procedura:
      - dzielimy zmianę na 8 sektorów,
      - dla każdego sprawdzamy ostrość granicy,
      - liczymy B = 8 - liczba ostrych sektorów.
    Zwraca: (B, debug_image)
    """
    mask = _ensure_binary(mask)
    cX, cY = find_lesion_center(mask)
    debug_image = image.copy() if debug else None

    # Podział na sektory
    octal_regions = divide_into_octal_parts(mask, cX, cY, debug_image)
    sharp_sectors = 0

    # Ocena każdego sektora
    for idx, region in enumerate(octal_regions):
        is_sharp, sc, tc = analyze_transition_perpendicular(
            region_mask=region,
            image=image,
            threshold=threshold,
            line_length=line_length,
            target_samples_per_sector=target_samples_per_sector,
            debug_image=debug_image,
            lesion_mask=mask,
            line_thickness=2,
            use_canny=use_canny,
            dilate_region_iters=dilate_region_iters,
            draw_full_profile=draw_full_profile,
            draw_sector_contour=draw_sector_contour,
            return_counts=True
        )
        if print_sector_stats:
            print(f"Sektor {idx}: sharp={is_sharp} (sharp_count={sc}, total={tc})")
        if is_sharp:
            sharp_sectors += 1

    # Wynik B = 8 - liczba ostrych sektorów
    B = 8 - sharp_sectors
    if debug and debug_image is not None:
        cv2.imwrite(debug_output_path, debug_image)
    return B