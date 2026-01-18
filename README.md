# Projekt zaliczeniowy – Image Classification (ML + MLOps)

## Opis
Projekt realizuje end-to-end pipeline klasyfikacji obrazów:
- przygotowanie danych
- trening (Custom CNN + Transfer Learning – ResNet18)
- śledzenie eksperymentów (MLflow)
- ewaluację (classification report, confusion matrix)
- konteneryzację (Docker)

Dataset: Intel Image Classification (Kaggle)

## Struktura
- src/ – kod treningu i modeli
- scripts/ – przygotowanie danych
- notebooks/ – EDA / wizualizacja wyników
- docker/ – Dockerfile + entrypoint
- docker-compose.yml – MLflow + trening

## Uruchomienie (Docker)
```bash
docker compose up --build
