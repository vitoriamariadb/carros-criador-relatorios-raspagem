# Arquitetura do Sistema

## Visão Geral

Sistema modular para web scraping, processamento de dados e predição de preços de veículos.

## Componentes

### 1. Scraper (`src/scraper/`)

**selenium_scraper.py**
- Web scraping com Selenium WebDriver
- Navegação automatizada
- Extração de elementos dinâmicos
- Suporte a paginação

**html_parser.py**
- Parsing HTML com BeautifulSoup4
- Extração de dados estruturados
- Limpeza e normalização inicial
- Suporte a múltiplos formatos

### 2. Data (`src/data/`)

**storage.py**
- Gerenciamento de persistência
- Suporte a JSON e CSV
- Organização raw/processed
- Versionamento de datasets

**cleaner.py**
- Limpeza e validação
- Padronização de valores
- Remoção de duplicatas
- Derivação de campos básicos

**feature_engineering.py**
- Criação de features para ML
- Encoding de categóricas
- Features de interação
- Normalização

### 3. Models (`src/models/`)

**price_predictor.py**
- Modelos de ML (sklearn)
- Random Forest, Gradient Boosting, Linear
- Avaliação e métricas
- Persistência de modelos

**predictor_pipeline.py**
- Pipeline end-to-end
- Integração cleaner + features + model
- Predição simplificada
- Serialização completa

### 4. Reports (`src/reports/`)

**report_generator.py**
- Relatórios HTML
- Estatísticas descritivas
- Exportação CSV

**visualizations.py**
- Gráficos com matplotlib/seaborn
- Análises visuais
- Comparações e tendências

## Fluxo de Dados

```
[Web] → [Scraper] → [Raw Storage]
                           ↓
                     [Cleaner]
                           ↓
                  [Feature Engineer]
                           ↓
                    [ML Model]
                           ↓
                   [Predictions]
                           ↓
              [Reports & Visualizations]
```

## Tecnologias

- **Python 3.8+**
- **Selenium**: Web scraping
- **BeautifulSoup4**: Parsing HTML
- **pandas**: Manipulação de dados
- **scikit-learn**: Machine Learning
- **matplotlib/seaborn**: Visualizações
- **pytest**: Testes

## Padrões de Design

- **Pipeline Pattern**: Processamento sequencial
- **Factory Pattern**: Criação de modelos
- **Context Manager**: Gerenciamento de recursos
- **Repository Pattern**: Acesso a dados
