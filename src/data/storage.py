"""
Módulo de armazenamento de dados.
"""
import json
import logging
import csv
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DataStorage:
    """Gerenciador de armazenamento de dados."""

    def __init__(self, base_path: str = 'data'):
        """
        Inicializa storage.

        Args:
            base_path: Diretório base para armazenamento
        """
        self.base_path = Path(base_path)
        self.raw_path = self.base_path / 'raw'
        self.processed_path = self.base_path / 'processed'

        self._create_directories()
        logger.info(f"Storage inicializado em {self.base_path}")

    def _create_directories(self):
        """Cria estrutura de diretórios."""
        self.raw_path.mkdir(parents=True, exist_ok=True)
        self.processed_path.mkdir(parents=True, exist_ok=True)

    def save_raw_data(self, data: List[Dict], filename: Optional[str] = None) -> Path:
        """
        Salva dados brutos.

        Args:
            data: Lista de dicionários com dados
            filename: Nome do arquivo (opcional)

        Returns:
            Path do arquivo salvo
        """
        if not filename:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'raw_data_{timestamp}.json'

        filepath = self.raw_path / filename

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"Dados brutos salvos: {filepath} ({len(data)} registros)")
        return filepath

    def load_raw_data(self, filename: str) -> List[Dict]:
        """
        Carrega dados brutos.

        Args:
            filename: Nome do arquivo

        Returns:
            Lista de dicionários
        """
        filepath = self.raw_path / filename

        if not filepath.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {filepath}")

        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        logger.info(f"Dados brutos carregados: {filepath} ({len(data)} registros)")
        return data

    def save_to_csv(self, data: List[Dict], filename: str, raw: bool = False) -> Path:
        """
        Salva dados em CSV.

        Args:
            data: Lista de dicionários
            filename: Nome do arquivo
            raw: Se True, salva em raw/, senão em processed/

        Returns:
            Path do arquivo salvo
        """
        path = self.raw_path if raw else self.processed_path
        filepath = path / filename

        if not data:
            logger.warning("Lista de dados vazia, nenhum arquivo criado")
            return filepath

        df = pd.DataFrame(data)
        df.to_csv(filepath, index=False, encoding='utf-8')

        logger.info(f"CSV salvo: {filepath} ({len(data)} registros)")
        return filepath

    def load_from_csv(self, filename: str, raw: bool = False) -> pd.DataFrame:
        """
        Carrega dados de CSV.

        Args:
            filename: Nome do arquivo
            raw: Se True, busca em raw/, senão em processed/

        Returns:
            DataFrame pandas
        """
        path = self.raw_path if raw else self.processed_path
        filepath = path / filename

        if not filepath.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {filepath}")

        df = pd.read_csv(filepath, encoding='utf-8')
        logger.info(f"CSV carregado: {filepath} ({len(df)} registros)")
        return df

    def save_processed_data(self, df: pd.DataFrame, filename: str) -> Path:
        """
        Salva dados processados.

        Args:
            df: DataFrame com dados processados
            filename: Nome do arquivo

        Returns:
            Path do arquivo salvo
        """
        filepath = self.processed_path / filename
        df.to_csv(filepath, index=False, encoding='utf-8')

        logger.info(f"Dados processados salvos: {filepath} ({len(df)} registros)")
        return filepath

    def append_data(self, data: List[Dict], filename: str) -> Path:
        """
        Adiciona dados a arquivo existente.

        Args:
            data: Lista de dicionários
            filename: Nome do arquivo

        Returns:
            Path do arquivo
        """
        filepath = self.raw_path / filename

        # Carrega dados existentes se arquivo existe
        existing_data = []
        if filepath.exists():
            existing_data = self.load_raw_data(filename)

        # Combina dados
        combined_data = existing_data + data

        # Salva tudo
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(combined_data, f, ensure_ascii=False, indent=2)

        logger.info(
            f"Dados adicionados: {filepath} "
            f"({len(data)} novos, {len(combined_data)} total)"
        )
        return filepath

    def list_files(self, raw: bool = True) -> List[Path]:
        """
        Lista arquivos no diretório.

        Args:
            raw: Se True, lista raw/, senão processed/

        Returns:
            Lista de Paths
        """
        path = self.raw_path if raw else self.processed_path
        files = list(path.glob('*'))
        return sorted(files)

    def get_latest_file(self, pattern: str = '*', raw: bool = True) -> Optional[Path]:
        """
        Retorna arquivo mais recente que corresponde ao padrão.

        Args:
            pattern: Padrão de busca
            raw: Se True, busca em raw/, senão em processed/

        Returns:
            Path do arquivo mais recente ou None
        """
        path = self.raw_path if raw else self.processed_path
        files = list(path.glob(pattern))

        if not files:
            return None

        return max(files, key=lambda p: p.stat().st_mtime)

    def delete_file(self, filename: str, raw: bool = True) -> bool:
        """
        Remove arquivo.

        Args:
            filename: Nome do arquivo
            raw: Se True, remove de raw/, senão de processed/

        Returns:
            True se removido com sucesso
        """
        path = self.raw_path if raw else self.processed_path
        filepath = path / filename

        if filepath.exists():
            filepath.unlink()
            logger.info(f"Arquivo removido: {filepath}")
            return True

        logger.warning(f"Arquivo não encontrado: {filepath}")
        return False


# "O conhecimento vem, mas a sabedoria permanece." - Alfred Tennyson

