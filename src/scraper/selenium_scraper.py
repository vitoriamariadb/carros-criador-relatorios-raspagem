"""
Módulo de web scraping usando Selenium WebDriver.
"""
import logging
from pathlib import Path
from typing import List, Dict, Optional
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, NoSuchElementException


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CarScraper:
    """Scraper de dados de veículos usando Selenium."""

    def __init__(self, headless: bool = True, timeout: int = 10):
        """
        Inicializa o scraper.

        Args:
            headless: Executar navegador em modo headless
            timeout: Timeout padrão para esperas (segundos)
        """
        self.timeout = timeout
        self.driver = self._init_driver(headless)
        logger.info("Scraper inicializado")

    def _init_driver(self, headless: bool) -> webdriver.Chrome:
        """Inicializa o driver do Chrome com opções configuradas."""
        options = Options()
        if headless:
            options.add_argument('--headless')
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        options.add_argument('--disable-gpu')
        options.add_argument('--window-size=1920,1080')
        options.add_argument('user-agent=Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36')

        driver = webdriver.Chrome(options=options)
        return driver

    def scrape_listings(self, url: str, max_pages: int = 5) -> List[Dict]:
        """
        Raspa listagens de veículos.

        Args:
            url: URL da página de listagem
            max_pages: Número máximo de páginas para raspar

        Returns:
            Lista de dicionários com dados dos veículos
        """
        all_listings = []

        for page in range(1, max_pages + 1):
            logger.info(f"Raspando página {page}/{max_pages}")

            try:
                page_url = f"{url}?page={page}"
                self.driver.get(page_url)

                # Aguarda carregamento dos elementos
                wait = WebDriverWait(self.driver, self.timeout)
                wait.until(
                    EC.presence_of_element_located((By.CLASS_NAME, "vehicle-card"))
                )

                # Extrai elementos da página
                listings = self._extract_page_listings()
                all_listings.extend(listings)

                logger.info(f"Extraídos {len(listings)} veículos da página {page}")

            except TimeoutException:
                logger.warning(f"Timeout na página {page}")
                break
            except Exception as e:
                logger.error(f"Erro ao raspar página {page}: {e}")
                continue

        logger.info(f"Total de veículos raspados: {len(all_listings)}")
        return all_listings

    def _extract_page_listings(self) -> List[Dict]:
        """Extrai dados de todos os veículos da página atual."""
        listings = []

        try:
            cards = self.driver.find_elements(By.CLASS_NAME, "vehicle-card")

            for card in cards:
                listing = self._extract_vehicle_data(card)
                if listing:
                    listings.append(listing)

        except NoSuchElementException as e:
            logger.error(f"Elemento não encontrado: {e}")

        return listings

    def _extract_vehicle_data(self, element) -> Optional[Dict]:
        """
        Extrai dados de um veículo específico.

        Args:
            element: Elemento Selenium contendo dados do veículo

        Returns:
            Dicionário com dados do veículo ou None
        """
        try:
            data = {
                'titulo': self._safe_find(element, By.CLASS_NAME, 'vehicle-title'),
                'preco': self._safe_find(element, By.CLASS_NAME, 'vehicle-price'),
                'ano': self._safe_find(element, By.CLASS_NAME, 'vehicle-year'),
                'km': self._safe_find(element, By.CLASS_NAME, 'vehicle-km'),
                'combustivel': self._safe_find(element, By.CLASS_NAME, 'vehicle-fuel'),
                'cambio': self._safe_find(element, By.CLASS_NAME, 'vehicle-transmission'),
                'cor': self._safe_find(element, By.CLASS_NAME, 'vehicle-color'),
                'url': self._safe_find_attribute(element, By.TAG_NAME, 'a', 'href')
            }

            return data if data['titulo'] else None

        except Exception as e:
            logger.error(f"Erro ao extrair dados do veículo: {e}")
            return None

    def _safe_find(self, element, by: By, value: str) -> Optional[str]:
        """Busca elemento de forma segura, retornando None se não encontrado."""
        try:
            return element.find_element(by, value).text.strip()
        except NoSuchElementException:
            return None

    def _safe_find_attribute(
        self,
        element,
        by: By,
        value: str,
        attribute: str
    ) -> Optional[str]:
        """Busca atributo de elemento de forma segura."""
        try:
            return element.find_element(by, value).get_attribute(attribute)
        except NoSuchElementException:
            return None

    def close(self):
        """Fecha o navegador e libera recursos."""
        if self.driver:
            self.driver.quit()
            logger.info("Scraper encerrado")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


# "A disciplina é a ponte entre objetivos e conquistas." - Jim Rohn

