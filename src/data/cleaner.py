"""
Módulo de limpeza e preparação de dados.
"""
import logging
import re
from typing import Dict, List, Optional
import pandas as pd
import numpy as np


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataCleaner:
    """Limpeza e preparação de dados de veículos."""

    def __init__(self):
        """Inicializa cleaner."""
        self.fuel_mapping = {
            'gasolina': 'Gasolina',
            'alcool': 'Álcool',
            'etanol': 'Álcool',
            'flex': 'Flex',
            'diesel': 'Diesel',
            'gnv': 'GNV',
            'hibrido': 'Híbrido',
            'eletrico': 'Elétrico'
        }

        self.transmission_mapping = {
            'manual': 'Manual',
            'automático': 'Automático',
            'automática': 'Automático',
            'automatico': 'Automático',
            'automatica': 'Automático',
            'cvt': 'Automático',
            'automatizado': 'Automatizado',
            'semi': 'Automatizado'
        }

        logger.info("Cleaner inicializado")

    def clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Limpa e padroniza DataFrame completo.

        Args:
            df: DataFrame bruto

        Returns:
            DataFrame limpo
        """
        logger.info(f"Iniciando limpeza de {len(df)} registros")

        df_clean = df.copy()

        # Remove duplicatas
        df_clean = self._remove_duplicates(df_clean)

        # Limpa campos individuais
        df_clean['titulo'] = df_clean['titulo'].apply(self._clean_text)
        df_clean['preco'] = df_clean['preco'].apply(self._clean_price)
        df_clean['ano'] = df_clean['ano'].apply(self._clean_year)
        df_clean['km'] = df_clean['km'].apply(self._clean_km)
        df_clean['combustivel'] = df_clean['combustivel'].apply(self._clean_fuel)
        df_clean['cambio'] = df_clean['cambio'].apply(self._clean_transmission)
        df_clean['cor'] = df_clean['cor'].apply(self._clean_text)

        # Extrai marca e modelo se não existirem
        if 'marca' not in df_clean.columns or df_clean['marca'].isna().all():
            df_clean['marca'] = df_clean['titulo'].apply(self._extract_brand)

        if 'modelo' not in df_clean.columns or df_clean['modelo'].isna().all():
            df_clean['modelo'] = df_clean['titulo'].apply(self._extract_model)

        # Remove registros inválidos
        df_clean = self._remove_invalid_records(df_clean)

        # Adiciona campos derivados
        df_clean = self._add_derived_fields(df_clean)

        logger.info(f"Limpeza concluída: {len(df_clean)} registros válidos")
        return df_clean

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove registros duplicados."""
        initial_count = len(df)

        # Remove duplicatas baseado em título e preço
        df_dedup = df.drop_duplicates(subset=['titulo', 'preco'], keep='first')

        removed = initial_count - len(df_dedup)
        if removed > 0:
            logger.info(f"Removidas {removed} duplicatas")

        return df_dedup

    def _clean_text(self, text: Optional[str]) -> Optional[str]:
        """Limpa e padroniza texto."""
        if pd.isna(text) or not text:
            return None

        # Remove espaços extras e quebras de linha
        clean = ' '.join(str(text).split())

        # Capitaliza
        clean = clean.title()

        return clean if clean else None

    def _clean_price(self, price) -> Optional[float]:
        """Limpa e converte preço."""
        if pd.isna(price):
            return None

        if isinstance(price, (int, float)):
            value = float(price)
            if 5000 <= value <= 1000000:
                return value
            return None

        # Remove caracteres não numéricos
        price_str = str(price)
        price_clean = re.sub(r'[^\d,.]', '', price_str)
        price_clean = price_clean.replace('.', '').replace(',', '.')

        try:
            value = float(price_clean)
            # Validação básica (entre R$ 5.000 e R$ 1.000.000)
            if 5000 <= value <= 1000000:
                return value
        except ValueError:
            pass

        return None

    def _clean_year(self, year) -> Optional[int]:
        """Limpa e converte ano."""
        if pd.isna(year):
            return None

        # Se já é número
        if isinstance(year, (int, float)):
            year_int = int(year)
            if 1990 <= year_int <= 2025:
                return year_int
            return None

        # Extrai ano de string
        year_str = str(year)
        year_match = re.search(r'\b(19\d{2}|20[0-2]\d)\b', year_str)

        if year_match:
            return int(year_match.group())

        return None

    def _clean_km(self, km) -> Optional[int]:
        """Limpa e converte quilometragem."""
        if pd.isna(km):
            return None

        # Se já é número
        if isinstance(km, (int, float)):
            km_int = int(km)
            if 0 <= km_int <= 500000:
                return km_int
            return None

        # Remove não-dígitos
        km_str = str(km)
        km_clean = re.sub(r'\D', '', km_str)

        try:
            value = int(km_clean)
            if 0 <= value <= 500000:
                return value
        except ValueError:
            pass

        return None

    def _clean_fuel(self, fuel: Optional[str]) -> Optional[str]:
        """Padroniza tipo de combustível."""
        if pd.isna(fuel) or not fuel:
            return None

        fuel_lower = str(fuel).lower().strip()

        for key, value in self.fuel_mapping.items():
            if key in fuel_lower:
                return value

        return None

    def _clean_transmission(self, transmission: Optional[str]) -> Optional[str]:
        """Padroniza tipo de câmbio."""
        if pd.isna(transmission) or not transmission:
            return None

        trans_lower = str(transmission).lower().strip()

        for key, value in self.transmission_mapping.items():
            if key in trans_lower:
                return value

        return None

    def _extract_brand(self, title: Optional[str]) -> Optional[str]:
        """Extrai marca do título."""
        if pd.isna(title) or not title:
            return None

        # Assume que a marca é a primeira palavra
        parts = str(title).split()
        return parts[0].title() if parts else None

    def _extract_model(self, title: Optional[str]) -> Optional[str]:
        """Extrai modelo do título."""
        if pd.isna(title) or not title:
            return None

        # Remove a marca (primeira palavra)
        parts = str(title).split()
        return ' '.join(parts[1:]).title() if len(parts) > 1 else None

    def _remove_invalid_records(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove registros com dados essenciais faltando."""
        initial_count = len(df)

        # Requer: título, preço, ano
        df_valid = df.dropna(subset=['titulo', 'preco', 'ano'])

        removed = initial_count - len(df_valid)
        if removed > 0:
            logger.info(f"Removidos {removed} registros inválidos")

        return df_valid

    def _add_derived_fields(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adiciona campos calculados."""
        df_enhanced = df.copy()

        # Idade do veículo
        current_year = 2021  # Ano do projeto
        df_enhanced['idade'] = current_year - df_enhanced['ano']

        # Categoria de preço
        df_enhanced['categoria_preco'] = pd.cut(
            df_enhanced['preco'],
            bins=[0, 30000, 60000, 100000, float('inf')],
            labels=['Econômico', 'Médio', 'Premium', 'Luxo']
        )

        # Categoria de KM
        df_enhanced['categoria_km'] = pd.cut(
            df_enhanced['km'].fillna(0),
            bins=[0, 50000, 100000, 150000, float('inf')],
            labels=['Baixa', 'Média', 'Alta', 'Muito Alta']
        )

        # Categoria de idade
        df_enhanced['categoria_idade'] = pd.cut(
            df_enhanced['idade'],
            bins=[0, 3, 7, 15, float('inf')],
            labels=['Novo', 'Semi-novo', 'Usado', 'Antigo']
        )

        return df_enhanced


# "A perfeição não é alcançável, mas se perseguirmos a perfeição podemos alcançar a excelência." - Vince Lombardi

