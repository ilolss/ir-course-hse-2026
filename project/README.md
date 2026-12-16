# Переранжирование VK MARCO

Ник на Kaggle — `ilolss`. [Соревнование](https://www.kaggle.com/competitions/search-project-vk-ir-hse-fall-2026)

[Презентация для защиты (PDF)](docs/presentation.pdf)

## Воспроизведение сабмишна

Команды выполняются из корня репозитория. Для локального запуска используется Python 3.12. Для скачивания данных через CLI требуется авторизация в Kaggle и принятие правил соревнования.

```bash
python3.12 -m venv .venvs/vkmarco
source .venvs/vkmarco/bin/activate
python -m pip install -r project/requirements.txt kaggle
mkdir -p project/data/results
kaggle competitions download -c search-project-vk-ir-hse-fall-2026 -p project/data
unzip project/data/search-project-vk-ir-hse-fall-2026.zip -d project/data
```

Для итоговой модели нужен PyTorch с CUDA. В Kaggle используйте окружение образа с GPU и доступом к интернету. Команда установки для Linux с CUDA 12.6 приведена ниже. [Сборки PyTorch](https://pytorch.org/get-started/previous-versions/)

```bash
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126
```

```bash
python project/solution.py --submission_file project/data/results/bge-reproduced.csv project/data
```

Открытые веса BGE-reranker-v2-m3 скачиваются автоматически с фиксированной ревизии `953dc6f`. Результат записывается в формате `ObjectId,Score`. [Веса модели](https://huggingface.co/BAAI/bge-reranker-v2-m3/tree/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e)

На двух NVIDIA T4 по 16 ГБ инференс теста занял 5 мин. Прогон с подготовкой данных и валидацией занял 13,4 мин. Ориентир для запуска — 8 ГиБ оперативной памяти и 30 ГБ диска.

Сравнение моделей и команды валидации приведены в [отчёте](report.md).
