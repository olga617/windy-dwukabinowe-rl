# Symulator ruchu dwukabinowych wind ze sterowaniem opartym na uczeniu ze wzmocnieniem

Kod źródłowy do pracy inżynierskiej „Symulator ruchu dwukabinowych wind ze sterowaniem opartym na uczeniu ze wzmocnieniem”

Olga Dziuba

Politechnika Wrocławska, Wydział Informatyki i Telekomunikacji, 2026

## Wymagania
- Python 3.10 (testowano 3.10.11, Windows)
- biblioteki z pliku `requirements.txt` (NumPy, pandas, Streamlit)
- przeglądarka internetowa

## Instalacja
```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux / macOS
pip install -r requirements.txt
```

## Uruchomienie
 - `streamlit run app.py` - interfejs graficzny, otwiera się w przeglądarce
 - `python experiments_praca.py` - badania z rozdziału 5
 - `python experiments_praca.py --quick` - krótki test działania skryptu badań 
 - `python test_fixes.py` - testy poprawności silnika symulacji 

## Pliki
 - `config.py` - parametry budynku, ruchu, czasu, uczenia i wizualizacji 
 - `rules.py` - fazy doby, generator zgłoszeń, przydział pokładu 
 - `simulation.py` - pasażerowie, windy, środowisko symulacji 
 - `agents.py` - dyspozytory: losowy, klasyczny, Q-learning 
 - `render.py` - rysunek budynku (SVG) 
 - `app.py` - interfejs graficzny (Streamlit) 
 - `experiments_praca.py` - badania opisane w pracy 
 - `experiments.py` - badania wstępne 
 - `test_fixes.py` - testy poprawności 
