"""
Testes para módulos de scraping.
"""
import pytest
from bs4 import BeautifulSoup
from src.scraper.html_parser import HTMLParser


class TestHTMLParser:
    """Testes para HTMLParser."""

    def setup_method(self):
        """Setup executado antes de cada teste."""
        self.parser = HTMLParser()

    def test_parser_initialization(self):
        """Testa inicialização do parser."""
        assert self.parser is not None

    def test_extract_text(self):
        """Testa extração de texto."""
        html = '<div class="test-class">Texto de Teste</div>'
        soup = BeautifulSoup(html, 'lxml')

        result = self.parser._extract_text(soup, 'test-class')
        assert result == 'Texto De Teste'

    def test_extract_text_missing_element(self):
        """Testa extração de elemento inexistente."""
        html = '<div class="other-class">Texto</div>'
        soup = BeautifulSoup(html, 'lxml')

        result = self.parser._extract_text(soup, 'missing-class')
        assert result is None

    def test_extract_price_valid(self):
        """Testa extração de preço válido."""
        html = '<div class="vehicle-price">R$ 45.000,00</div>'
        soup = BeautifulSoup(html, 'lxml')
        card = soup.find('div')

        result = self.parser._extract_price(card)
        assert result == 45000.0

    def test_extract_price_different_formats(self):
        """Testa extração de preço em diferentes formatos."""
        test_cases = [
            ('R$ 45.000,00', 45000.0),
            ('R$ 120.500', 120500.0),
            ('78900', 78900.0),
            ('R$35.000', 35000.0)
        ]

        for price_text, expected in test_cases:
            html = f'<div class="vehicle-price">{price_text}</div>'
            soup = BeautifulSoup(html, 'lxml')
            card = soup.find('div')

            result = self.parser._extract_price(card)
            assert result == expected

    def test_extract_price_invalid(self):
        """Testa extração de preço inválido."""
        html = '<div class="vehicle-price">Preço sob consulta</div>'
        soup = BeautifulSoup(html, 'lxml')
        card = soup.find('div')

        result = self.parser._extract_price(card)
        assert result is None

    def test_extract_year_valid(self):
        """Testa extração de ano válido."""
        html = '<div class="vehicle-year">2020</div>'
        soup = BeautifulSoup(html, 'lxml')
        card = soup.find('div')

        result = self.parser._extract_year(card)
        assert result == 2020

    def test_extract_year_with_text(self):
        """Testa extração de ano com texto adicional."""
        html = '<div class="vehicle-year">Ano: 2019/2020</div>'
        soup = BeautifulSoup(html, 'lxml')
        card = soup.find('div')

        result = self.parser._extract_year(card)
        assert result == 2019

    def test_extract_km_valid(self):
        """Testa extração de KM válido."""
        html = '<div class="vehicle-km">50.000 km</div>'
        soup = BeautifulSoup(html, 'lxml')
        card = soup.find('div')

        result = self.parser._extract_km(card)
        assert result == 50000

    def test_extract_km_different_formats(self):
        """Testa extração de KM em diferentes formatos."""
        test_cases = [
            ('120.500 km', 120500),
            ('85000', 85000),
            ('25.000km', 25000),
            ('150 mil km', 150000)
        ]

        for km_text, expected in test_cases:
            html = f'<div class="vehicle-km">{km_text}</div>'
            soup = BeautifulSoup(html, 'lxml')
            card = soup.find('div')

            result = self.parser._extract_km(card)
            assert result == expected

    def test_extract_brand(self):
        """Testa extração de marca."""
        html = '<div class="vehicle-title">Toyota Corolla 2020</div>'
        soup = BeautifulSoup(html, 'lxml')
        card = soup.find('div')

        result = self.parser._extract_brand(card)
        assert result == 'Toyota'

    def test_extract_model(self):
        """Testa extração de modelo."""
        html = '<div class="vehicle-title">Honda Civic Touring</div>'
        soup = BeautifulSoup(html, 'lxml')
        card = soup.find('div')

        result = self.parser._extract_model(card)
        assert result == 'Civic Touring'

    def test_parse_vehicle_card_complete(self):
        """Testa parsing de card completo."""
        html = """
        <div class="vehicle-card">
            <div class="vehicle-title">Volkswagen Gol 1.6</div>
            <div class="vehicle-price">R$ 35.000,00</div>
            <div class="vehicle-year">2018</div>
            <div class="vehicle-km">60.000 km</div>
            <div class="vehicle-fuel">Flex</div>
            <div class="vehicle-transmission">Manual</div>
            <div class="vehicle-color">Prata</div>
            <a href="/detalhes/123">Ver detalhes</a>
        </div>
        """
        soup = BeautifulSoup(html, 'lxml')
        card = soup.find('div', class_='vehicle-card')

        result = self.parser._parse_vehicle_card(card)

        assert result is not None
        assert result['titulo'] == 'Volkswagen Gol 1.6'
        assert result['preco'] == 35000.0
        assert result['ano'] == 2018
        assert result['km'] == 60000
        assert result['combustivel'] == 'Flex'
        assert result['cambio'] == 'Manual'
        assert result['cor'] == 'Prata'
        assert result['marca'] == 'Volkswagen'
        assert result['modelo'] == 'Gol 1.6'

    def test_parse_vehicle_card_missing_data(self):
        """Testa parsing de card com dados faltando."""
        html = """
        <div class="vehicle-card">
            <div class="vehicle-title">Fiat Uno</div>
            <div class="vehicle-price">R$ 25.000</div>
        </div>
        """
        soup = BeautifulSoup(html, 'lxml')
        card = soup.find('div', class_='vehicle-card')

        result = self.parser._parse_vehicle_card(card)

        assert result is not None
        assert result['titulo'] == 'Fiat Uno'
        assert result['preco'] == 25000.0
        assert result['ano'] is None
        assert result['km'] is None

    def test_parse_listing_page(self):
        """Testa parsing de página de listagem."""
        html = """
        <html>
        <body>
            <div class="vehicle-card">
                <div class="vehicle-title">Carro 1</div>
                <div class="vehicle-price">R$ 30.000</div>
            </div>
            <div class="vehicle-card">
                <div class="vehicle-title">Carro 2</div>
                <div class="vehicle-price">R$ 40.000</div>
            </div>
        </body>
        </html>
        """

        result = self.parser.parse_listing_page(html)

        assert len(result) == 2
        assert result[0]['titulo'] == 'Carro 1'
        assert result[1]['titulo'] == 'Carro 2'


# "Testes não são uma garantia de ausência de bugs, mas aumentam a confiança." - Edsger Dijkstra

