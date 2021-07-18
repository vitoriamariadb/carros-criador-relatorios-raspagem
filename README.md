# Carros Raspagem - Análise de Mercado Automotivo

Sistema completo de web scraping e análise de dados para mercado automotivo com predição de preços usando Machine Learning.

## Funcionalidades

- Web scraping automatizado com Selenium
- Parsing e extração de dados estruturados
- Limpeza e preparação de dados
- Feature engineering para ML
- Modelo de predição de preços (Random Forest, Gradient Boosting)
- Geração automática de relatórios HTML
- Visualizações e análises estatísticas
- Pipeline completo end-to-end

## Requisitos

- Python 3.8+
- Selenium WebDriver
- BeautifulSoup4
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- pytest

## Instalação

```bash
git clone <repository>
cd Carros_Criador_Relatorios_Raspagem
pip install -r requirements.txt
```

## Uso Rápido

### Scraping

```python
from src.scraper.selenium_scraper import CarScraper

with CarScraper(headless=True) as scraper:
    listings = scraper.scrape_listings('https://exemplo.com/carros', max_pages=5)
```

### Pipeline de Predição

```python
from src.models.predictor_pipeline import PredictionPipeline

pipeline = PredictionPipeline('random_forest')
metrics = pipeline.train_pipeline(df_raw, test_size=0.2)
df_predictions = pipeline.predict(df_new)
```

### Relatórios

```python
from src.reports.report_generator import ReportGenerator
from src.reports.visualizations import Visualizer

report_gen = ReportGenerator()
report_gen.generate_summary_report(df_clean)

viz = Visualizer()
viz.generate_all_charts(df_clean)
```

## Estrutura do Projeto

```
.
├── src/
│   ├── scraper/          # Módulos de web scraping
│   │   ├── selenium_scraper.py
│   │   └── html_parser.py
│   ├── data/             # Processamento de dados
│   │   ├── storage.py
│   │   ├── cleaner.py
│   │   └── feature_engineering.py
│   ├── models/           # Modelos de ML
│   │   ├── price_predictor.py
│   │   └── predictor_pipeline.py
│   └── reports/          # Geração de relatórios
│       ├── report_generator.py
│       └── visualizations.py
├── tests/                # Testes unitários
│   ├── test_scraper.py
│   └── test_models.py
├── notebooks/            # Jupyter notebooks
├── data/                 # Dados raw e processados
│   ├── raw/
│   └── processed/
├── config/               # Arquivos de configuração
├── docs/                 # Documentação
│   ├── USAGE.md
│   └── ARCHITECTURE.md
└── main.py              # Script principal
```

## Documentação

- [Guia de Uso](docs/USAGE.md)
- [Arquitetura](docs/ARCHITECTURE.md)

## Testes

```bash
# Executar todos os testes
pytest tests/ -v

# Testes específicos
pytest tests/test_scraper.py -v
pytest tests/test_models.py -v
```

## Tecnologias

- Python 3.8+
- Selenium (Web scraping)
- BeautifulSoup4 (Parsing HTML)
- pandas, numpy (Manipulação de dados)
- scikit-learn (Machine Learning)
- matplotlib, seaborn (Visualizações)
- pytest (Testes)

## Características Técnicas

- Código modular e reutilizável
- Type hints para melhor documentação
- Logging estruturado
- Testes unitários abrangentes
- Pipeline end-to-end automatizado
- Suporte a múltiplos modelos de ML
- Relatórios HTML responsivos

## Licença

MIT

## Contribuindo

Contribuições são bem-vindas. Por favor, abra uma issue para discutir mudanças maiores.
