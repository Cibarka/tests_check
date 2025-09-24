import cv2
import easyocr
import numpy as np


class PracticalFormScanner:
    """Практический сканер для бланков с рукописным текстом"""

    def __init__(self):
        self.easy_ocr = easyocr.Reader(["en", "ru"])
        self.preprocessor = ImagePreprocessor()

    def scan_handwritten_form(self, image_path, field_coordinates):
        """
        Сканирование бланка с рукописными полями

        Args:
            field_coordinates: словарь с координатами полей
            Example:
            {
                'name': (100, 150, 200, 40),
                'id': (100, 200, 150, 40),
                'date': (400, 150, 120, 40)
            }
        """
        image = cv2.imread(image_path)
        results = {}

        for field_name, coords in field_coordinates.items():
            x, y, w, h = coords
            field_roi = image[y : y + h, x : x + w]

            # Предобработка для рукописного текста
            processed = self.preprocessor.enhance_handwriting(field_roi)

            # Распознавание
            text = self.recognize_with_fallback(processed)
            results[field_name] = text

        return results

    def recognize_with_fallback(self, image):
        """Распознавание с несколькими fallback методами"""
        methods = [
            self._recognize_easyocr,
            self._recognize_tesseract,
            self._recognize_keras_ocr,
        ]

        for method in methods:
            try:
                text = method(image)
                if text and len(text.strip()) > 0:
                    return text.strip()
            except:
                continue

        return ""


class ImagePreprocessor:
    """Предобработка изображений для улучшения распознавания"""

    def enhance_handwriting(self, image):
        """Улучшение рукописного текста"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 1. Удаление шума
        denoised = cv2.fastNlMeansDenoising(gray)

        # 2. Увеличение контраста
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        contrast_enhanced = clahe.apply(denoised)

        # 3. Улучшение резкости
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        sharpened = cv2.filter2D(contrast_enhanced, -1, kernel)

        return sharpened
