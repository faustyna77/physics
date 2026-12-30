# UpsilonNet

Sieć neuronowa (PyTorch), która szuka rozpadów mezonu Υ → μ⁺μ⁻ w rzeczywistych danych detektora CMS (2016, 13 TeV), oraz aplikacja pokazująca jej działanie.

**Wynik:** przy ustalonym z góry odrzuceniu 90% tła istotność sygnału rośnie z 1,75 σ do 5,3 σ, a S/B z 0,065 do 0,70. Omówienie i ograniczenia: [results/wnioski.md](results/wnioski.md).

## Uruchomienie aplikacji

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Dane po selekcji i wytrenowane sieci są w repozytorium, więc niczego nie trzeba pobierać ani trenować.

## Odtworzenie badania

```bash
pip install -r requirements-dev.txt
python -m src.dataset       # opcjonalnie: pobiera 11 GB z Zenodo i robi selekcję
python -m src.train         # 400 sieci, ok. 3 min na laptopie
python -m src.experiments   # E1-E4 i próbki kontrolne
python -m pytest tests
```

## Metoda

1. **Selekcja:** dwa miony tight ID, wyzwalacz TrkMu15_DoubleTrkMu5, pT > 17 i > 8 GeV, izolacja obu > 0,55. Zostaje 12 332 zdarzeń.
2. **Trening CWoLa:** sieć odróżnia region masy 9,0–10,6 GeV od pasm bocznych (5–16 GeV). Wejścia: pT pary i parametry zderzenia IP3D obu mionów. Masa nie jest wejściem.
3. **Ocena:** 5-krotna walidacja krzyżowa × 5 inicjalizacji. Zdarzenie oceniają tylko sieci, które go nie widziały.
4. **Statystyka:** tło exp(wielomian 5. stopnia) dopasowane w pasmach bocznych, istotność z profilowanego ilorazu wiarygodności.
5. **Kontrole:** pary o tych samych znakach, trening z wymieszaną masą, próbka izolowana, bootstrap.

## Struktura

| Plik | Zawartość |
|---|---|
| `app.py` | aplikacja Streamlit |
| `src/dataset.py`, `src/physics.py`, `src/preprocessing.py` | dane, masa niezmiennicza, cechy |
| `src/model.py`, `src/train.py`, `src/inference.py` | sieć, trening, ocena zdarzeń i wartości Shapleya |
| `src/evaluate.py`, `src/experiments.py` | statystyka i eksperymenty |
| `models/upsilonnet.pt` | wagi wszystkich sieci |

## Źródła

- R. Gambhir, R. Mastandrea, B. Nachman, J. Thaler, *Isolating Unisolated Upsilons with Anomaly Detection in CMS Open Data*, Phys. Rev. Lett. 135, 021902 (2025), [arXiv:2502.14036](https://arxiv.org/abs/2502.14036)
- Dane: [10.5281/zenodo.14618719](https://zenodo.org/records/14618719), CC BY 4.0. `data/processed/dimuons.parquet` to ich podzbiór po selekcji.
