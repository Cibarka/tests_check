# main.py
import json

import cv2
import numpy as np
from config import TEST_FORM_CONFIG
from scaner import PracticalFormScanner


def main():
    print("=== ТЕСТИРОВАНИЕ СКАНЕРА БЛАНКОВ ===\n")

    # Инициализация сканера
    scanner = PracticalFormScanner()

    # Путь к тестовому изображению бланка
    # Замените на путь к вашему изображению
    image_path = "/home/sanni/test_answer_form.jpg"

    print(f"Используется изображение: {image_path}")
    print(f"Конфигурация полей: {list(TEST_FORM_CONFIG.keys())}")

    # Сканирование бланка
    try:
        results = scanner.scan_handwritten_form(image_path, TEST_FORM_CONFIG)

        # Вывод результатов
        print("\n=== РЕЗУЛЬТАТЫ РАСПОЗНАВАНИЯ ===")
        for field_name, text in results.items():
            print(f"{field_name}: '{text}'")

        # Сохранение результатов
        save_results(results, "scan_results.json")

        # Визуализация результатов
        visualize_results(image_path, TEST_FORM_CONFIG, results)

    except Exception as e:
        print(f"Ошибка при сканировании: {e}")
        print("\nПроверьте наличие библиотек:")
        print("pip install easyocr opencv-python keras-ocr")


def save_results(results, filename):
    """Сохранение результатов в JSON файл"""
    try:
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nРезультаты сохранены в: {filename}")
    except Exception as e:
        print(f"Ошибка сохранения результатов: {e}")


def visualize_results(image_path, field_config, results):
    """Визуализация результатов с выделением полей"""
    try:
        image = cv2.imread(image_path)
        if image is None:
            return

        # Создаем копию для визуализации
        vis_image = image.copy()

        for field_name, coords in field_config.items():
            x, y, w, h = coords

            # Рисуем bounding box
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Добавляем распознанный текст
            text = results.get(field_name, "")
            cv2.putText(
                vis_image,
                f"{field_name}: {text}",
                (x, y - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 255),
                1,
            )

        # Сохраняем визуализацию
        output_path = "visualized_results.jpg"
        cv2.imwrite(output_path, vis_image)
        print(f"Визуализация сохранена: {output_path}")

        # Показываем изображение (если доступен GUI)
        try:
            # Уменьшаем изображение для отображения если оно слишком большое
            h, w = vis_image.shape[:2]
            if w > 1000:
                scale = 1000 / w
                vis_image = cv2.resize(vis_image, (int(w * scale), int(h * scale)))

            cv2.imshow("Результаты распознавания", vis_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except:
            print("Графический интерфейс недоступен для отображения изображения")

    except Exception as e:
        print(f"Ошибка визуализации: {e}")


def test_preprocessor():
    """Тестирование предобработки изображений"""
    print("\n=== ТЕСТ ПРЕДОБРАБОТКИ ===")

    # Создаем тестовое изображение с текстом
    test_img = np.ones((100, 300, 3), dtype=np.uint8) * 255
    cv2.putText(
        test_img,
        "Тестовый текст",
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        2,
    )

    # Тестируем предобработку
    preprocessor = PracticalFormScanner().preprocessor
    processed = preprocessor.enhance_handwriting(test_img)

    print("Предобработка завершена успешно")
    print(f"Размер исходного изображения: {test_img.shape}")
    print(f"Размер обработанного изображения: {processed.shape}")


if __name__ == "__main__":
    # Проверка зависимостей
    try:
        print("Проверка зависимостей")
        import easyocr
        import keras_ocr

        print("Успех")
    except ImportError as e:
        print("Неудалос импортировать зависимости")
        print(e)

    # Запуск тестов
    test_preprocessor()
    main()
