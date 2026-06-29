import cv2
import numpy as np

# === IMPORTY DWÓCH PODEJŚĆ ===
from preprocessingA import extract_lesion as extract_lesion_A
from preprocessingB import extract_lesion as extract_lesion_B

# === POMOCNICZE METRYKI ===
def _mask_coverage(mask):
    # Procent powierzchni obrazu zajmowanej przez maskę (0..1)
    h, w = mask.shape[:2]
    if h == 0 or w == 0:
        return 0.0
    return float((mask > 0).sum()) / float(h * w)

def _contour_solidity(cnt):
    # „Solidność” konturu = pole konturu / pole otoczki wypukłej (0..1).
    # Niska solidność zwykle oznacza pierścieniowy/obręczowy kształt (niepożądane).
    try:
        area = cv2.contourArea(cnt)
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull) + 1e-6
        return float(area) / float(hull_area)
    except Exception:
        return 0.0

def _mask_main_contour(mask):
    # Największy kontur w masce (po RETR_EXTERNAL)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    return max(cnts, key=cv2.contourArea)

def _mask_touches_edge(mask, edge_margin=0):
    # True, jeśli jakikolwiek biały piksel maski dotyka krawędzi obrazu
    # (lub leży w odległości edge_margin od krawędzi).
    h, w = mask.shape[:2]
    if h == 0 or w == 0:
        return False
    m = edge_margin
    if (mask[0:m+1, :] > 0).any(): return True              # górna krawędź
    if (mask[h-1-m:h, :] > 0).any(): return True            # dolna krawędź
    if (mask[:, 0:m+1] > 0).any(): return True              # lewa krawędź
    if (mask[:, w-1-m:w] > 0).any(): return True            # prawa krawędź
    return False

def _mask_ok(mask, cnt, coverage_min, coverage_max, solidity_min):
    # Walidacja jakości maski wg prostych heurystyk:
    #  - pokrycie obrazu w akceptowalnym zakresie,
    #  - solidność konturu powyżej progu.
    cov = _mask_coverage(mask)
    if cov <= coverage_min or cov >= coverage_max:
        return False
    if cnt is None:
        cnt = _mask_main_contour(mask)
        if cnt is None:
            return False
    sol = _contour_solidity(cnt)
    if sol < solidity_min:
        return False
    return True

# === HYBRYDA ===
def extract_lesion_hybrid(image,
                          coverage_min=0.005,   # 0.5% — zbyt małe maski odrzucamy
                          coverage_max=0.35,    # 35% — zbyt duże (zalane tłem) odrzucamy
                          solidity_min=0.60,    # niska solidność => często „pierścienie/obręcze”
                          edge_margin=0,        # przy dotyku krawędzi (± edge_margin) preferuj A
                          debug=False):
    """
    Hybrydowa segmentacja:
      1) Spróbuj segmentacji metodą B.
      2) Jeśli maska B dotyka krawędzi → natychmiastowy fallback do A.
      3) Sprawdź heurystyki (coverage/solidity):
         - jeśli OK → zwróć wynik B,
         - jeśli NIE → fallback do A.
    Zwraca: (wycięty_fragment, maska, kontur)
    """
    # --- spróbuj B ---
    try:
        extracted_B, mask_B, cnt_B = extract_lesion_B(image)
        if mask_B is None:
            raise ValueError("Maska B = None")
        if mask_B.dtype != np.uint8:
            mask_B = mask_B.astype(np.uint8)

        # REGUŁA 1: maska dotyka krawędzi → preferujemy metodę A
        if _mask_touches_edge(mask_B, edge_margin=edge_margin):
            if debug:
                print(f"[HYBRID] B touches edge → fallback to A (edge_margin={edge_margin})")
            raise RuntimeError("B_touches_edge")

        # REGUŁA 2: heurystyki jakości dla B (coverage + solidity)
        if _mask_ok(mask_B, cnt_B, coverage_min, coverage_max, solidity_min):
            if debug:
                covB = _mask_coverage(mask_B)
                solB = _contour_solidity(cnt_B) if cnt_B is not None else _contour_solidity(_mask_main_contour(mask_B))
                print(f"[HYBRID] Using B ✅  coverage={covB:.4f}, solidity={solB:.3f}")
            return extracted_B, mask_B, cnt_B
        else:
            if debug:
                covB = _mask_coverage(mask_B)
                solB = _contour_solidity(cnt_B) if cnt_B is not None else _contour_solidity(_mask_main_contour(mask_B))
                print(f"[HYBRID] B rejected (heuristics) ❌  coverage={covB:.4f}, solidity={solB:.3f}")
    except Exception as e:
        # Jakiekolwiek niepowodzenie lub odrzucenie B → fallback do A
        if debug:
            print(f"[HYBRID] B failed / rejected → {e}")

    # --- fallback do A ---
    if debug:
        print("[HYBRID] Falling back to A…")
    extracted_A, mask_A, cnt_A = extract_lesion_A(image)
    if mask_A is not None and mask_A.dtype != np.uint8:
        mask_A = mask_A.astype(np.uint8)
    return extracted_A, mask_A, cnt_A