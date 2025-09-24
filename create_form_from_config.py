# create_form_from_config.py
import cv2
import numpy as np


def create_form_from_config(
    config,
    output_path="/home/sanni/Documents/tests_check/tests_check/generated_form.jpg",
    form_title="Бланк",
):
    """
    Создает бланк точно соответствующий конфигурации полей

    Args:
        config: словарь с координатами полей {'field_name': (x, y, w, h)}
        output_path: путь для сохранения бланка
        form_title: заголовок бланка
    """

    # A4
    width = 2480
    height = 3508

    # Создаем белый холст
    form = np.ones((height, width, 3), dtype=np.uint8) * 255

    # Добавляем заголовок
    cv2.putText(
        form,
        form_title,
        (width // 2 - 150, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 0, 0),
        2,
    )

    # Рисуем разделительную линию
    cv2.line(form, (50, 70), (width - 50, 70), (0, 0, 0), 1)

    # Создаем поля согласно конфигурации
    for field_name, coords in config.items():
        x, y, w, h = coords

        # Поле ввода (прямоугольник)
        cv2.rectangle(form, (x, y), (x + w, y + h), (0, 0, 0), 2)

    # Сохраняем бланк
    cv2.imwrite(output_path, form)
    print(f"✅ Бланк создан: {output_path}")
    print(f"📏 Размер: {width}x{height} пикселей")
    print(f"📊 Количество полей: {len(config)}")

    return output_path


def create_test_form():
    """Создает тестовый бланк по TEST_FORM_CONFIG"""
    from config import TEST_FORM_CONFIG

    output_path = "test_answer_form.jpg"
    create_form_from_config(TEST_FORM_CONFIG, output_path, "")

    print("\n📋 Поля тестового бланка:")
    for field_name, coords in TEST_FORM_CONFIG.items():
        x, y, w, h = coords
        print(f"  {field_name}: ({x}, {y}, {w}, {h})")

    return output_path


if __name__ == "__main__":
    print("🎯 ГЕНЕРАТОР БЛАНКОВ ПО КОНФИГУРАЦИИ")
    print("=" * 50)
    print("\n2. Создание тестового бланка...")
    test_form = create_test_form()
    print("✅ Бланк созданы успешно!")
    print("📁 Файл:")
    print(f"   - Тестовый бланк: {test_form}")
    print("\n🎉 Теперь вы можете использовать эти бланки для тестирования сканера!")
