from omegaconf import OmegaConf
from config import BASE_DIR, config


def save_best_params(name, best_params):
    config_py_path = BASE_DIR / 'config.py' 
    
    # Подготавливаем текст с параметрами для вставки
    # Очищаем параметры от типов numpy (int64, float64), превращая их в стандартные типы Python
    pure_params = {
        (k.replace('model__', '') if k.startswith('model__') else k): (v.item() if hasattr(v, 'item') else v)
        for k, v in best_params.items()
    }

    # 1. Напрямую обновляем параметры в объекте конфигурации в памяти
    if 'ml' not in config:
        config.ml = {}
    if 'best_model' not in config.ml:
        config.ml.best_model = {}

    config.ml.best_model.name = name
    config.ml.best_model.params = pure_params

    # 2. Переводим объект в обычный словарь Python
    config_dict = OmegaConf.to_container(config, resolve=False)

    # 3. Рекурсивно превращаем все абсолютные пути обратно в строки, 
    # чтобы они записывались как 'data/train.csv' вместо WindowsPath
    def clean_paths(d):
        if isinstance(d, dict):
            return {k: clean_paths(v) for k, v in d.items()}
        elif isinstance(d, list):
            return [clean_paths(v) for v in d]
        elif hasattr(d, 'as_posix'):  # Проверка на Path-объекты
            return d.as_posix()
        return d

    final_dict = clean_paths(config_dict)

    # 4. Форматируем словарь в идеальный текст с правильными отступами
    import json
    pretty_config = json.dumps(final_dict, indent=4, ensure_ascii=False)

    pretty_config = pretty_config.replace("true", "True")
    pretty_config = pretty_config.replace("false", "False")
    pretty_config = pretty_config.replace("null", "None")
    # 5. Собираем чистый код файла config.py с нуля
    new_code = (
        "from omegaconf import OmegaConf\n"
        "from pathlib import Path\n\n"
        "BASE_DIR = Path(__file__).resolve().parent\n\n"
        f"config = {pretty_config}\n\n"
        "config = OmegaConf.create(config)\n"
    )

    # 6. Полностью перезаписываем файл config.py
    with open(config_py_path, 'w', encoding='utf-8') as f:
        f.write(new_code)

    print(f"Файл {config_py_path.name} успешно обновлен!")
