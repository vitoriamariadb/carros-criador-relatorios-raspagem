"""
Módulo de parsing HTML usando BeautifulSoup4.
"""
import logging
import re
from typing import Dict, List, Optional
from bs4 import BeautifulSoup


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class HTMLParser:
    """Parser de HTML para extração de dados de veículos."""

    def __init__(self):
        """Inicializa o parser."""
        logger.info("Parser HTML inicializado")

    def parse_listing_page(self, html: str) -> List[Dict]:
        """
        Faz parsing de página de listagem.

        Args:
            html: Código HTML da página

        Returns:
            Lista de dicionários com dados dos veículos
        """
        soup = BeautifulSoup(html, 'lxml')
        vehicles = []

        cards = soup.find_all('div', class_='vehicle-card')
        logger.info(f"Encontrados {len(cards)} cards de veículos")

        for card in cards:
            vehicle = self._parse_vehicle_card(card)
            if vehicle:
                vehicles.append(vehicle)

        return vehicles

    def _parse_vehicle_card(self, card) -> Optional[Dict]:
        """
        Extrai dados de um card de veículo.

        Args:
            card: Elemento BeautifulSoup do card

        Returns:
            Dicionário com dados ou None
        """
        try:
            vehicle = {
                'titulo': self._extract_text(card, 'vehicle-title'),
                'preco': self._extract_price(card),
                'ano': self._extract_year(card),
                'km': self._extract_km(card),
                'combustivel': self._extract_text(card, 'vehicle-fuel'),
                'cambio': self._extract_text(card, 'vehicle-transmission'),
                'cor': self._extract_text(card, 'vehicle-color'),
                'marca': self._extract_brand(card),
                'modelo': self._extract_model(card),
                'url': self._extract_url(card)
            }

            return vehicle if vehicle['titulo'] else None

        except Exception as e:
            logger.error(f"Erro ao fazer parsing de card: {e}")
            return None

    def parse_detail_page(self, html: str) -> Dict:
        """
        Faz parsing de página de detalhes do veículo.

        Args:
            html: Código HTML da página

        Returns:
            Dicionário com dados detalhados
        """
        soup = BeautifulSoup(html, 'lxml')

        details = {
            'descricao': self._extract_description(soup),
            'especificacoes': self._extract_specifications(soup),
            'opcionais': self._extract_features(soup),
            'vendedor': self._extract_seller_info(soup),
            'localizacao': self._extract_location(soup),
            'imagens': self._extract_images(soup)
        }

        return details

    def _extract_text(self, element, class_name: str) -> Optional[str]:
        """Extrai texto de elemento por classe."""
        elem = element.find(class_=class_name)
        if not elem:
            classes = element.get('class', [])
            if class_name in classes:
                elem = element
        if elem:
            text = elem.get_text(strip=True)
            return text.title() if text else None
        return None

    def _extract_price(self, card) -> Optional[float]:
        """Extrai e converte preço."""
        price_text = self._extract_text(card, 'vehicle-price')
        if not price_text:
            return None

        # Remove caracteres não numéricos exceto ponto e vírgula
        price_clean = re.sub(r'[^\d,.]', '', price_text)
        price_clean = price_clean.replace('.', '').replace(',', '.')

        try:
            return float(price_clean)
        except ValueError:
            logger.warning(f"Não foi possível converter preço: {price_text}")
            return None

    def _extract_year(self, card) -> Optional[int]:
        """Extrai e converte ano."""
        year_text = self._extract_text(card, 'vehicle-year')
        if not year_text:
            return None

        # Extrai apenas dígitos
        year_match = re.search(r'\d{4}', year_text)
        if year_match:
            try:
                return int(year_match.group())
            except ValueError:
                pass

        return None

    def _extract_km(self, card) -> Optional[int]:
        """Extrai e converte quilometragem."""
        km_text = self._extract_text(card, 'vehicle-km')
        if not km_text:
            return None

        mil_match = re.search(r'(\d+)\s*mil', km_text, re.IGNORECASE)
        if mil_match:
            return int(mil_match.group(1)) * 1000

        km_clean = re.sub(r'\D', '', km_text)

        try:
            return int(km_clean) if km_clean else None
        except ValueError:
            return None

    def _extract_brand(self, card) -> Optional[str]:
        """Extrai marca do veículo."""
        title = self._extract_text(card, 'vehicle-title')
        if title:
            # Assume que a marca é a primeira palavra do título
            return title.split()[0] if title else None
        return None

    def _extract_model(self, card) -> Optional[str]:
        """Extrai modelo do veículo."""
        title = self._extract_text(card, 'vehicle-title')
        if title:
            # Remove a marca (primeira palavra)
            parts = title.split()
            return ' '.join(parts[1:]) if len(parts) > 1 else None
        return None

    def _extract_url(self, card) -> Optional[str]:
        """Extrai URL do anúncio."""
        link = card.find('a', href=True)
        return link['href'] if link else None

    def _extract_description(self, soup) -> Optional[str]:
        """Extrai descrição completa."""
        desc = soup.find('div', class_='vehicle-description')
        return desc.get_text(strip=True) if desc else None

    def _extract_specifications(self, soup) -> Dict:
        """Extrai especificações técnicas."""
        specs = {}
        spec_table = soup.find('table', class_='specifications')

        if spec_table:
            rows = spec_table.find_all('tr')
            for row in rows:
                cells = row.find_all(['td', 'th'])
                if len(cells) == 2:
                    key = cells[0].get_text(strip=True)
                    value = cells[1].get_text(strip=True)
                    specs[key] = value

        return specs

    def _extract_features(self, soup) -> List[str]:
        """Extrai lista de opcionais."""
        features = []
        feature_list = soup.find('ul', class_='features-list')

        if feature_list:
            items = feature_list.find_all('li')
            features = [item.get_text(strip=True) for item in items]

        return features

    def _extract_seller_info(self, soup) -> Dict:
        """Extrai informações do vendedor."""
        seller = {}
        seller_div = soup.find('div', class_='seller-info')

        if seller_div:
            seller['nome'] = self._extract_text(seller_div, 'seller-name')
            seller['telefone'] = self._extract_text(seller_div, 'seller-phone')
            seller['tipo'] = self._extract_text(seller_div, 'seller-type')

        return seller

    def _extract_location(self, soup) -> Optional[str]:
        """Extrai localização."""
        location = soup.find('span', class_='vehicle-location')
        return location.get_text(strip=True) if location else None

    def _extract_images(self, soup) -> List[str]:
        """Extrai URLs de imagens."""
        images = []
        gallery = soup.find('div', class_='image-gallery')

        if gallery:
            imgs = gallery.find_all('img', src=True)
            images = [img['src'] for img in imgs]

        return images


# "Simplicidade é o último grau de sofisticação." - Leonardo da Vinci

