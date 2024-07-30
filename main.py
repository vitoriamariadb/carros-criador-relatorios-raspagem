"""
Sistema principal de raspagem e análise de dados automotivos.
"""
import logging
from pathlib import Path
from src.data.storage import DataStorage
from src.data.cleaner import DataCleaner
from src.data.feature_engineering import FeatureEngineer
from src.models.predictor_pipeline import PredictionPipeline
from src.reports.report_generator import ReportGenerator
from src.reports.visualizations import Visualizer


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Executa pipeline completo de scraping, análise e relatórios."""
    print("=" * 70)
    print("Carros Raspagem - Sistema de Análise Automotiva")
    print("=" * 70)
    print()

    # Inicializa componentes
    storage = DataStorage()
    cleaner = DataCleaner()
    report_gen = ReportGenerator()
    viz = Visualizer()

    logger.info("Sistema inicializado")

    print("Componentes disponíveis:")
    print("  - Web Scraper (Selenium)")
    print("  - HTML Parser (BeautifulSoup)")
    print("  - Data Cleaner")
    print("  - Feature Engineer")
    print("  - Price Predictor (ML)")
    print("  - Report Generator")
    print("  - Visualizer")
    print()

    print("Para usar o sistema, consulte a documentação em docs/USAGE.md")
    print()

    # Exemplo de uso
    print("Exemplo de uso:")
    print()
    print("from src.models.predictor_pipeline import PredictionPipeline")
    print("from src.data.storage import DataStorage")
    print()
    print("# Carrega dados")
    print("storage = DataStorage()")
    print("df = storage.load_from_csv('data.csv', raw=True)")
    print()
    print("# Treina pipeline")
    print("pipeline = PredictionPipeline('random_forest')")
    print("metrics = pipeline.train_pipeline(df)")
    print()
    print("# Gera predições")
    print("df_pred = pipeline.predict(df_new)")
    print()

    logger.info("Sistema pronto para uso")


if __name__ == "__main__":
    main()


# "A excelência é um hábito, não um ato." - Aristóteles

