# Guia de Uso

Sistema de análise de mercado automotivo com web scraping e predição de preços.

## Instalação

```bash
pip install -r requirements.txt
```

## Uso Básico

### 1. Scraping de Dados

```python
from src.scraper.selenium_scraper import CarScraper
from src.scraper.html_parser import HTMLParser

# Inicializa scraper
with CarScraper(headless=True) as scraper:
    listings = scraper.scrape_listings('https://exemplo.com/carros', max_pages=5)

# Parse HTML
parser = HTMLParser()
vehicles = parser.parse_listing_page(html_content)
```

### 2. Limpeza e Preparação de Dados

```python
from src.data.cleaner import DataCleaner
from src.data.storage import DataStorage
import pandas as pd

# Carrega dados brutos
storage = DataStorage()
df_raw = storage.load_from_csv('raw_data.csv', raw=True)

# Limpa dados
cleaner = DataCleaner()
df_clean = cleaner.clean_dataframe(df_raw)

# Salva dados limpos
storage.save_processed_data(df_clean, 'clean_data.csv')
```

### 3. Feature Engineering

```python
from src.data.feature_engineering import FeatureEngineer

engineer = FeatureEngineer()

# Cria features
df_features = engineer.create_features(df_clean)

# Codifica variáveis categóricas
df_encoded = engineer.encode_categorical(
    df_features,
    ['marca', 'combustivel', 'cambio'],
    fit=True
)
```

### 4. Treino do Modelo

```python
from src.models.price_predictor import PricePredictor

# Inicializa modelo
predictor = PricePredictor('random_forest')

# Prepara dados
X = df_encoded[feature_columns]
y = df_encoded['preco']

# Treina
metrics = predictor.train(X, y, test_size=0.2)
print(f"R²: {metrics['test_r2']:.4f}")

# Salva modelo
predictor.save('models/price_model.joblib')
```

### 5. Pipeline Completo

```python
from src.models.predictor_pipeline import PredictionPipeline

# Inicializa pipeline
pipeline = PredictionPipeline('random_forest')

# Treina pipeline completo
metrics = pipeline.train_pipeline(df_raw, test_size=0.2)

# Prediz novos dados
df_predictions = pipeline.predict(df_new)

# Salva pipeline
pipeline.save('models/pipeline')
```

### 6. Geração de Relatórios

```python
from src.reports.report_generator import ReportGenerator
from src.reports.visualizations import Visualizer

# Relatórios
report_gen = ReportGenerator()
report_gen.generate_summary_report(df_clean)
report_gen.generate_prediction_report(df_predictions, metrics)

# Gráficos
viz = Visualizer()
viz.generate_all_charts(df_clean)
```

## Estrutura de Dados

### Dados Brutos

```python
{
    'titulo': 'Toyota Corolla XEi 2020',
    'preco': 85000,
    'ano': 2020,
    'km': 25000,
    'combustivel': 'Flex',
    'cambio': 'Automático',
    'cor': 'Prata',
    'marca': 'Toyota',
    'modelo': 'Corolla XEi'
}
```

### Dados Processados

Campos adicionais:
- `idade`: Idade do veículo em anos
- `km_por_ano`: Quilometragem média por ano
- `categoria_preco`: Categoria de preço (Econômico, Médio, Premium, Luxo)
- `is_novo`, `is_flex`, `is_automatico`: Features booleanas
- Features de agregação por marca e combustível

## Testes

```bash
# Executar todos os testes
pytest tests/ -v

# Testes específicos
pytest tests/test_scraper.py -v
pytest tests/test_models.py -v
```
