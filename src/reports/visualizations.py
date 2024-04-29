"""
Módulo de visualizações e gráficos.
"""
import logging
from pathlib import Path
from typing import Optional, List
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Visualizer:
    """Gerador de visualizações e gráficos."""

    def __init__(self, output_dir: str = 'reports/charts'):
        """
        Inicializa visualizador.

        Args:
            output_dir: Diretório para salvar gráficos
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Configurações de estilo
        sns.set_style('whitegrid')
        plt.rcParams['figure.figsize'] = (12, 6)
        plt.rcParams['font.size'] = 10

        logger.info(f"Visualizador inicializado: {self.output_dir}")

    def plot_price_distribution(
        self,
        df: pd.DataFrame,
        filename: str = 'price_distribution.png'
    ) -> Path:
        """
        Plota distribuição de preços.

        Args:
            df: DataFrame com dados
            filename: Nome do arquivo

        Returns:
            Path do arquivo salvo
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        # Histograma
        axes[0].hist(df['preco'], bins=50, color='skyblue', edgecolor='black')
        axes[0].set_xlabel('Preço (R$)')
        axes[0].set_ylabel('Frequência')
        axes[0].set_title('Distribuição de Preços')
        axes[0].grid(True, alpha=0.3)

        # Boxplot
        axes[1].boxplot(df['preco'])
        axes[1].set_ylabel('Preço (R$)')
        axes[1].set_title('Boxplot de Preços')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Gráfico salvo: {filepath}")
        return filepath

    def plot_price_by_brand(
        self,
        df: pd.DataFrame,
        top_n: int = 10,
        filename: str = 'price_by_brand.png'
    ) -> Path:
        """
        Plota preços por marca.

        Args:
            df: DataFrame
            top_n: Número de marcas para exibir
            filename: Nome do arquivo

        Returns:
            Path do arquivo
        """
        # Top marcas por volume
        top_brands = df['marca'].value_counts().head(top_n).index
        df_top = df[df['marca'].isin(top_brands)]

        plt.figure(figsize=(14, 8))

        # Boxplot
        df_top.boxplot(column='preco', by='marca', figsize=(14, 8))
        plt.xticks(rotation=45, ha='right')
        plt.xlabel('Marca')
        plt.ylabel('Preço (R$)')
        plt.title(f'Distribuição de Preços - Top {top_n} Marcas')
        plt.suptitle('')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Gráfico salvo: {filepath}")
        return filepath

    def plot_correlation_matrix(
        self,
        df: pd.DataFrame,
        filename: str = 'correlation_matrix.png'
    ) -> Path:
        """
        Plota matriz de correlação.

        Args:
            df: DataFrame
            filename: Nome do arquivo

        Returns:
            Path do arquivo
        """
        # Seleciona apenas colunas numéricas
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        correlation = df[numeric_cols].corr()

        plt.figure(figsize=(12, 10))
        sns.heatmap(
            correlation,
            annot=True,
            fmt='.2f',
            cmap='coolwarm',
            center=0,
            square=True,
            linewidths=1,
            cbar_kws={'shrink': 0.8}
        )
        plt.title('Matriz de Correlação')
        plt.tight_layout()

        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Gráfico salvo: {filepath}")
        return filepath

    def plot_year_distribution(
        self,
        df: pd.DataFrame,
        filename: str = 'year_distribution.png'
    ) -> Path:
        """
        Plota distribuição por ano.

        Args:
            df: DataFrame
            filename: Nome do arquivo

        Returns:
            Path do arquivo
        """
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))

        # Contagem por ano
        year_counts = df['ano'].value_counts().sort_index()
        axes[0].bar(year_counts.index, year_counts.values, color='steelblue')
        axes[0].set_xlabel('Ano')
        axes[0].set_ylabel('Quantidade')
        axes[0].set_title('Distribuição de Veículos por Ano')
        axes[0].grid(True, alpha=0.3)

        # Preço médio por ano
        year_price = df.groupby('ano')['preco'].mean()
        axes[1].plot(year_price.index, year_price.values, marker='o', linewidth=2)
        axes[1].set_xlabel('Ano')
        axes[1].set_ylabel('Preço Médio (R$)')
        axes[1].set_title('Preço Médio por Ano')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Gráfico salvo: {filepath}")
        return filepath

    def plot_km_vs_price(
        self,
        df: pd.DataFrame,
        filename: str = 'km_vs_price.png'
    ) -> Path:
        """
        Plota relação KM x Preço.

        Args:
            df: DataFrame
            filename: Nome do arquivo

        Returns:
            Path do arquivo
        """
        plt.figure(figsize=(12, 8))

        plt.scatter(df['km'], df['preco'], alpha=0.5, s=30)
        plt.xlabel('Quilometragem')
        plt.ylabel('Preço (R$)')
        plt.title('Relação entre Quilometragem e Preço')
        plt.grid(True, alpha=0.3)

        # Adiciona linha de tendência
        z = np.polyfit(df['km'], df['preco'], 1)
        p = np.poly1d(z)
        plt.plot(df['km'], p(df['km']), "r--", alpha=0.8, linewidth=2, label='Tendência')
        plt.legend()

        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Gráfico salvo: {filepath}")
        return filepath

    def plot_fuel_distribution(
        self,
        df: pd.DataFrame,
        filename: str = 'fuel_distribution.png'
    ) -> Path:
        """
        Plota distribuição por combustível.

        Args:
            df: DataFrame
            filename: Nome do arquivo

        Returns:
            Path do arquivo
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        # Gráfico de pizza
        fuel_counts = df['combustivel'].value_counts()
        axes[0].pie(
            fuel_counts.values,
            labels=fuel_counts.index,
            autopct='%1.1f%%',
            startangle=90
        )
        axes[0].set_title('Distribuição por Tipo de Combustível')

        # Preço médio por combustível
        fuel_price = df.groupby('combustivel')['preco'].mean().sort_values()
        axes[1].barh(fuel_price.index, fuel_price.values, color='coral')
        axes[1].set_xlabel('Preço Médio (R$)')
        axes[1].set_title('Preço Médio por Combustível')
        axes[1].grid(True, alpha=0.3, axis='x')

        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Gráfico salvo: {filepath}")
        return filepath

    def plot_prediction_analysis(
        self,
        df: pd.DataFrame,
        filename: str = 'prediction_analysis.png'
    ) -> Path:
        """
        Plota análise de predições.

        Args:
            df: DataFrame com preco e preco_predito
            filename: Nome do arquivo

        Returns:
            Path do arquivo
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Predito vs Real
        axes[0, 0].scatter(df['preco'], df['preco_predito'], alpha=0.5)
        axes[0, 0].plot([df['preco'].min(), df['preco'].max()],
                        [df['preco'].min(), df['preco'].max()],
                        'r--', linewidth=2)
        axes[0, 0].set_xlabel('Preço Real (R$)')
        axes[0, 0].set_ylabel('Preço Predito (R$)')
        axes[0, 0].set_title('Preço Predito vs Real')
        axes[0, 0].grid(True, alpha=0.3)

        # Resíduos
        residuals = df['preco'] - df['preco_predito']
        axes[0, 1].scatter(df['preco_predito'], residuals, alpha=0.5)
        axes[0, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0, 1].set_xlabel('Preço Predito (R$)')
        axes[0, 1].set_ylabel('Resíduos (R$)')
        axes[0, 1].set_title('Análise de Resíduos')
        axes[0, 1].grid(True, alpha=0.3)

        # Distribuição de resíduos
        axes[1, 0].hist(residuals, bins=50, color='skyblue', edgecolor='black')
        axes[1, 0].set_xlabel('Resíduos (R$)')
        axes[1, 0].set_ylabel('Frequência')
        axes[1, 0].set_title('Distribuição de Resíduos')
        axes[1, 0].grid(True, alpha=0.3)

        # Erro percentual
        if 'diferenca_percentual' in df.columns:
            axes[1, 1].hist(
                df['diferenca_percentual'],
                bins=50,
                color='lightcoral',
                edgecolor='black'
            )
            axes[1, 1].set_xlabel('Erro Percentual (%)')
            axes[1, 1].set_ylabel('Frequência')
            axes[1, 1].set_title('Distribuição de Erro Percentual')
            axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        filepath = self.output_dir / filename
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()

        logger.info(f"Gráfico salvo: {filepath}")
        return filepath

    def generate_all_charts(self, df: pd.DataFrame) -> List[Path]:
        """
        Gera todos os gráficos disponíveis.

        Args:
            df: DataFrame

        Returns:
            Lista de Paths dos arquivos gerados
        """
        logger.info("Gerando todos os gráficos")

        charts = []

        charts.append(self.plot_price_distribution(df))

        if 'marca' in df.columns:
            charts.append(self.plot_price_by_brand(df))

        charts.append(self.plot_correlation_matrix(df))

        if 'ano' in df.columns:
            charts.append(self.plot_year_distribution(df))

        if 'km' in df.columns:
            charts.append(self.plot_km_vs_price(df))

        if 'combustivel' in df.columns:
            charts.append(self.plot_fuel_distribution(df))

        if 'preco_predito' in df.columns:
            charts.append(self.plot_prediction_analysis(df))

        logger.info(f"Total de gráficos gerados: {len(charts)}")
        return charts


# "O que não pode ser medido não pode ser melhorado." - Peter Drucker

