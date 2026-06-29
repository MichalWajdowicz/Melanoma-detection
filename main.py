import os
import csv
import cv2
import numpy as np
import asymetria
import border as border
import hybrid as hb
from openpyxl import Workbook

# Dozwolone rozszerzenia obrazów wejściowych
IMAGE_EXTS = ('.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff')


def analiza(
    path,
    thresholds,
    mask_out_dir=None,
    border_thresholds=None,
    save_masks: bool = True
):
    """
    Analiza pojedynczego obrazu:
    - wycina zmianę i maskę,
    - (opcjonalnie) zapisuje maskę jako PNG,
    - liczy asymetrię i opcjonalnie border.
    Zwraca: dict {threshold -> asymmetry_value, ('border', threshold) -> border_value}
    """
    # Wczytaj obraz z podanej ścieżki
    image = cv2.imread(path)
    if image is None:
        print(f"⚠ Błąd wczytywania obrazu: {path}")
        return None

    # Wyodrębnienie zmiany metodą hybrydową
    try:
        lesion, mask, largest_contour = hb.extract_lesion_hybrid(image)
    except ValueError as e:
        print(f"⚠ Błąd dla pliku {path}: {e}")
        return None

    mask = mask.astype(np.uint8)

    # Zapis maski (jeśli wybrano opcję)
    if save_masks:
        base_name = os.path.splitext(os.path.basename(path))[0]
        mask_filename = f"{base_name}_mask.png"
        if mask_out_dir:
            os.makedirs(mask_out_dir, exist_ok=True)
            mask_path = os.path.join(mask_out_dir, mask_filename)
        else:
            mask_path = os.path.join(os.path.dirname(path), mask_filename)
        cv2.imwrite(mask_path, mask)

    # Znalezienie środka zmiany (środek ciężkości maski)
    cX, cY = asymetria.find_lesion_center(mask)
    results = {}

    # Liczenie asymetrii dla podanych progów
    for t in thresholds:
        asymmetry_value = asymetria.assess_asymmetry(mask, cX, cY, threshold=t, debug=False)
        results[t] = float(asymmetry_value[0])

    # Liczenie wskaźnika brzegów (border) dla podanych progów
    if border_thresholds:
        for bt in border_thresholds:
            border_value = border.estimate_border_character(image, mask, threshold=bt, debug=True)
            results[('border', bt)] = float(border_value)

    return results


def analyze_folder(
    folder_path,
    thresholds,
    mask_out_dir=None,
    border_thresholds=None,
    save_masks: bool = True
):
    """
    Analizuje wszystkie obrazy z folderu.
    Zwraca: {filename -> wyniki}
    """
    results = {}
    # Iteracja po plikach w katalogu
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        # Pomijanie plików innych niż obrazy
        if not (os.path.isfile(file_path) and filename.lower().endswith(IMAGE_EXTS)):
            continue

        print(f"Analizuję: {filename}")
        try:
            result = analiza(
                file_path,
                thresholds,
                mask_out_dir=mask_out_dir,
                border_thresholds=border_thresholds,
                save_masks=save_masks
            )
            if result is not None:
                results[filename] = result
            else:
                print(f"Pominięto plik {filename} – brak wyników.")
        except Exception as e:
            print(f"⚠ Błąd podczas analizy {filename}: {e}")

    return results


def save_results_to_csv(results, thresholds, output_file="results.csv", border_thresholds=None):
    """
    Zapisuje wyniki (asymetria + opcjonalnie border) do CSV.
    """
    with open(output_file, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        # Tworzenie nagłówka
        header = ["Filename"] + [f"Asymmetry_thr{t}" for t in thresholds]
        if border_thresholds:
            header += [f"Border_thr{bt}" for bt in border_thresholds]
        writer.writerow(header)

        # Wypełnianie pliku wynikami
        for filename, res in results.items():
            row = [filename]
            # asymetria
            row += [res.get(t, "") for t in thresholds]
            # border
            if border_thresholds:
                row += [res.get(('border', bt), "") for bt in border_thresholds]
            writer.writerow(row)


def save_results_to_excel(results, thresholds, output_file="results.xlsx", border_thresholds=None):
    """
    Zapisuje wyniki (asymetria + opcjonalnie border) do pliku Excel (.xlsx).
    """
    wb = Workbook()
    ws = wb.active
    ws.title = "Results"

    # Nagłówek
    header = ["Filename"] + [f"Asymmetry_thr{t}" for t in thresholds]
    if border_thresholds:
        header += [f"Border_thr{bt}" for bt in border_thresholds]
    ws.append(header)

    # Dane
    for filename, res in results.items():
        row = [filename]
        row += [res.get(t, "") for t in thresholds]  # asymetria
        if border_thresholds:  # border
            row += [res.get(('border', bt), "") for bt in border_thresholds]
        ws.append(row)

    # Zapis do pliku Excel
    wb.save(output_file)
    print(f"Wyniki zapisane do pliku: {output_file}")


def compute_iou(pred_mask, gt_mask):
    """Oblicza IoU (Intersection over Union) między dwiema maskami binarnymi."""
    pred_bin = (pred_mask > 0).astype(np.uint8)
    gt_bin = (gt_mask > 0).astype(np.uint8)
    intersection = np.logical_and(pred_bin, gt_bin).sum()
    union = np.logical_or(pred_bin, gt_bin).sum()
    return float(intersection) / float(union) if union > 0 else 0.0


def evaluate_saved_masks(pred_mask_dir, gt_folder, gt_suffix="_lesion", gt_ext=".bmp"):
    """
    Porównuje zapisane maski *_mask.png z ground truth (maskami eksperckimi).
    Zwraca dict {filename: iou}
    """
    results = {}
    if not os.path.isdir(pred_mask_dir):
        print(f"⚠ Nie znaleziono folderu z maskami predykcji: {pred_mask_dir}")
        return results

    # Iteracja po maskach predykcji
    for filename in os.listdir(pred_mask_dir):
        if not filename.lower().endswith("_mask.png"):
            continue

        base = filename[:-len("_mask.png")]
        pred_path = os.path.join(pred_mask_dir, filename)
        gt_path = os.path.join(gt_folder, f"{base}{gt_suffix}{gt_ext}")

        if not os.path.exists(gt_path):
            print(f"⚠ Brak maski ground truth: {gt_path}")
            continue

        # Wczytanie masek (predykcja i GT)
        pred_mask = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)

        if pred_mask is None or gt_mask is None:
            print(f"⚠ Błąd wczytywania maski dla: {filename}")
            continue

        results[filename] = compute_iou(pred_mask, gt_mask)

    return results


# ===== Przykład użycia =====
if __name__ == "__main__":
    # Ścieżki wejściowe
    # folder_path = r"mel"
    # folder_path = r"zdrowe"
    folder_path = r"atypowe"

    # Progi asymetrii
    thresholds = [0.91]
    # Progi dla brzegów (border)
    border_thresholds = [0.5,0.6,0.7,0.8,0.9]  # ustaw na None jeśli nie liczysz border
    # Ścieżka do zapisu masek predykcji
    folder_mask_base = r"wlasne"
    pred_masks_out_dir = os.path.join(folder_mask_base, "atypowe")

    # Przełączniki
    save_masks = True         # czy zapisywać maski *_mask.png
    compute_iou_flag = False   # czy liczyć IoU względem masek GT

    # Ścieżki do masek GT
    mask_gt_folder = r"maskiTrue/atypowe"
    gt_suffix = "_lesion"
    gt_ext = ".bmp"

    # ANALIZA OBRAZÓW
    results = analyze_folder(
        folder_path,
        thresholds,
        mask_out_dir=pred_masks_out_dir,
        border_thresholds=border_thresholds,
        save_masks=save_masks
    )

    # ZAPIS CSV
    save_results_to_csv(
        results,
        thresholds,
        output_file=os.path.join(folder_path, "results.csv"),
        border_thresholds=border_thresholds
    )

    # ZAPIS EXCEL
    save_results_to_excel(
        results,
        thresholds,
        output_file=os.path.join(folder_path, "results.xlsx"),
        border_thresholds=border_thresholds
    )

    # Wypisanie wyników w konsoli
    for file, res in results.items():
        asym_vals = ", ".join([f"thr={t}: {res[t]:.4f}" for t in thresholds if t in res])
        print(f"{file}: {asym_vals}")
        if border_thresholds:
            bvals = ", ".join([f"bthr={bt}: {res.get(('border', bt), float('nan')):.4f}" for bt in border_thresholds])
            print(f"{file} [BORDER]: {bvals}")

    # (OPCJONALNIE) Ewaluacja IoU względem masek eksperckich
    if compute_iou_flag:
        iou_results = evaluate_saved_masks(
            pred_masks_out_dir,
            mask_gt_folder,
            gt_suffix=gt_suffix,
            gt_ext=gt_ext
        )
        if iou_results:
            print("\nIoU dla zapisanych masek:")
            for fname, iou in iou_results.items():
                print(f"{fname}: IoU={iou:.4f}")
            print(f"Średnie IoU: {np.mean(list(iou_results.values())):.4f}")
        else:
            print("Brak wyników IoU (sprawdź ścieżki/GT).")