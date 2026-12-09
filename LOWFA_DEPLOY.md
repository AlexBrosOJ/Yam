# Развёртывание CoughScan LowFA

`coughscan_lowfa.keras` — модель из прогона `20261209_074344_167638Z`. Файл занимает 25,46 MiB и хранится в Git. Модель использует 2079 признаков и тот же `cough_scaler_final_optimized.pkl`.

## Стенд в Timeweb Cloud

В App Platform открой приложение Yam и создай стенд из ветки `deploy/lowfa-20261209`. Возьми версию Python, команды сборки и запуска из работающего приложения. У стенда будет отдельный URL.

Укажи переменные стенда.

```dotenv
COUGH_MODEL=lowfa
COUGH_LOWFA_THRESHOLD=0.6607764959335327
ENABLE_LEGACY_ENHANCEMENT=false
MIN_RMS=0
MIN_PEAK=0
DB_PATH=cough_db.db
AUDIO_STORAGE_PATH=cough_audio_storage
```

На `/health` проверь `status=healthy`, `model_variant=lowfa`, `features_dimension=2079` и порог `0.6607764959335327`. Отправь на `/upload` секундные WAV с кашлем, фоном и цифровой тишиной. В ответах есть `model_variant`, `probability`, `threshold` и `cough_detected`. В `/upload` условие срабатывания — оценка строго выше порога.

В отчёте прогона этот порог дал 48 найденных и 37 ложных эпизодов на зашумлённом EPFL. Сервер с порогом `0.70` дал 45 найденных и 104 ложных эпизода. Строгий порог LowFA `0.851158082485199` снизил ложные эпизоды до двух, при этом нашёл 18 из 228 кашлевых эпизодов.

## Рабочий сервис и откат

Перед обновлением сохрани согласованную копию `cough_db.db` и `cough_audio_storage` вне контейнера, а также настройки и коммит предыдущей версии. Удобно сделать снимок при паузе входящих записей. Проверь, что копия открывается и WAV доступны. Деплой и откат коммита App Platform пересоздают контейнер, поэтому восстановление записей нужно предусмотреть отдельно.

После проверки стенда выкладывай тот же коммит с настройками LowFA и проверяй `/health` и `/upload`. Для возврата к старой модели в этой ветке задай `COUGH_MODEL=baseline` и `COUGH_THRESHOLD=0.70` и перезапусти деплой. Если не запускается сама сборка, можно выбрать предыдущий коммит во вкладке «Деплой».

[Стенды Timeweb](https://timeweb.cloud/docs/apps/stands) · [Деплой и откат](https://timeweb.cloud/docs/apps/deployment) · [Хранение данных](https://timeweb.cloud/docs/apps/how-it-works)
