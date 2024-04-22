"""
Módulo de geração de relatórios.
"""
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional
import pandas as pd


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ReportGenerator:
    """Gerador de relatórios de análise."""

    def __init__(self, output_dir: str = 'reports'):
        """
        Inicializa gerador.

        Args:
            output_dir: Diretório para salvar relatórios
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Gerador de relatórios inicializado: {self.output_dir}")

    def generate_summary_report(
        self,
        df: pd.DataFrame,
        filename: Optional[str] = None
    ) -> Path:
        """
        Gera relatório resumo.

        Args:
            df: DataFrame com dados
            filename: Nome do arquivo (opcional)

        Returns:
            Path do relatório gerado
        """
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'summary_report_{timestamp}.html'

        filepath = self.output_dir / filename

        # Gera estatísticas
        stats = self._generate_statistics(df)

        # Cria HTML
        html = self._create_html_report(stats, df)

        # Salva
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html)

        logger.info(f"Relatório resumo gerado: {filepath}")
        return filepath

    def _generate_statistics(self, df: pd.DataFrame) -> Dict:
        """Gera estatísticas descritivas."""
        stats = {
            'total_registros': len(df),
            'colunas': len(df.columns),
            'periodo_dados': {
                'ano_min': int(df['ano'].min()) if 'ano' in df.columns else None,
                'ano_max': int(df['ano'].max()) if 'ano' in df.columns else None
            }
        }

        # Estatísticas de preço
        if 'preco' in df.columns:
            stats['preco'] = {
                'media': float(df['preco'].mean()),
                'mediana': float(df['preco'].median()),
                'min': float(df['preco'].min()),
                'max': float(df['preco'].max()),
                'std': float(df['preco'].std())
            }

        # Estatísticas de km
        if 'km' in df.columns:
            stats['km'] = {
                'media': float(df['km'].mean()),
                'mediana': float(df['km'].median()),
                'min': float(df['km'].min()),
                'max': float(df['km'].max())
            }

        # Distribuição por marca
        if 'marca' in df.columns:
            stats['top_marcas'] = df['marca'].value_counts().head(10).to_dict()

        # Distribuição por combustível
        if 'combustivel' in df.columns:
            stats['combustivel_dist'] = df['combustivel'].value_counts().to_dict()

        # Distribuição por câmbio
        if 'cambio' in df.columns:
            stats['cambio_dist'] = df['cambio'].value_counts().to_dict()

        return stats

    def _create_html_report(self, stats: Dict, df: pd.DataFrame) -> str:
        """Cria relatório HTML."""
        html = f"""
<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Relatório de Análise - Carros</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #333;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #555;
            margin-top: 30px;
            border-left: 4px solid #4CAF50;
            padding-left: 10px;
        }}
        .stat-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .stat-card {{
            background-color: #f9f9f9;
            padding: 20px;
            border-radius: 5px;
            border-left: 4px solid #4CAF50;
        }}
        .stat-label {{
            font-size: 14px;
            color: #777;
            margin-bottom: 5px;
        }}
        .stat-value {{
            font-size: 24px;
            font-weight: bold;
            color: #333;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #4CAF50;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .footer {{
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
            color: #777;
            font-size: 12px;
            text-align: center;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Relatório de Análise - Mercado Automotivo</h1>
        <p><strong>Data de Geração:</strong> {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}</p>

        <h2>Visão Geral</h2>
        <div class="stat-grid">
            <div class="stat-card">
                <div class="stat-label">Total de Registros</div>
                <div class="stat-value">{stats['total_registros']:,}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Período dos Dados</div>
                <div class="stat-value">
                    {stats['periodo_dados']['ano_min']} - {stats['periodo_dados']['ano_max']}
                </div>
            </div>
        </div>

        <h2>Estatísticas de Preço</h2>
        <div class="stat-grid">
            <div class="stat-card">
                <div class="stat-label">Preço Médio</div>
                <div class="stat-value">R$ {stats['preco']['media']:,.2f}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Preço Mediano</div>
                <div class="stat-value">R$ {stats['preco']['mediana']:,.2f}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Preço Mínimo</div>
                <div class="stat-value">R$ {stats['preco']['min']:,.2f}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Preço Máximo</div>
                <div class="stat-value">R$ {stats['preco']['max']:,.2f}</div>
            </div>
        </div>

        <h2>Top 10 Marcas</h2>
        <table>
            <thead>
                <tr>
                    <th>Marca</th>
                    <th>Quantidade</th>
                    <th>Percentual</th>
                </tr>
            </thead>
            <tbody>
                {self._create_table_rows(stats['top_marcas'], stats['total_registros'])}
            </tbody>
        </table>

        <h2>Distribuição por Combustível</h2>
        <table>
            <thead>
                <tr>
                    <th>Tipo</th>
                    <th>Quantidade</th>
                    <th>Percentual</th>
                </tr>
            </thead>
            <tbody>
                {self._create_table_rows(stats['combustivel_dist'], stats['total_registros'])}
            </tbody>
        </table>

        <div class="footer">
            <p>Sistema de Análise de Mercado Automotivo</p>
        </div>
    </div>
</body>
</html>
"""
        return html

    def _create_table_rows(self, data: Dict, total: int) -> str:
        """Cria linhas de tabela HTML."""
        rows = []
        for key, value in data.items():
            percentage = (value / total * 100) if total > 0 else 0
            rows.append(f"""
                <tr>
                    <td>{key}</td>
                    <td>{value:,}</td>
                    <td>{percentage:.1f}%</td>
                </tr>
            """)
        return ''.join(rows)

    def generate_prediction_report(
        self,
        df: pd.DataFrame,
        metrics: Dict,
        filename: Optional[str] = None
    ) -> Path:
        """
        Gera relatório de predições.

        Args:
            df: DataFrame com predições
            metrics: Métricas do modelo
            filename: Nome do arquivo

        Returns:
            Path do relatório
        """
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'prediction_report_{timestamp}.html'

        filepath = self.output_dir / filename

        html = self._create_prediction_html(df, metrics)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html)

        logger.info(f"Relatório de predições gerado: {filepath}")
        return filepath

    def _create_prediction_html(self, df: pd.DataFrame, metrics: Dict) -> str:
        """Cria relatório HTML de predições."""
        html = f"""
<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <title>Relatório de Predições</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        .metric {{ display: inline-block; margin: 10px; padding: 15px;
                  background-color: #f0f0f0; border-radius: 5px; }}
        table {{ border-collapse: collapse; width: 100%; margin-top: 20px; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #4CAF50; color: white; }}
    </style>
</head>
<body>
    <h1>Relatório de Predições de Preços</h1>
    <h2>Métricas do Modelo</h2>
    <div class="metric">
        <strong>R² (Teste):</strong> {metrics.get('test_r2', 0):.4f}
    </div>
    <div class="metric">
        <strong>RMSE (Teste):</strong> R$ {metrics.get('test_rmse', 0):,.2f}
    </div>
    <div class="metric">
        <strong>MAE (Teste):</strong> R$ {metrics.get('test_mae', 0):,.2f}
    </div>

    <h2>Amostra de Predições</h2>
    {df.head(20).to_html(classes='dataframe', index=False)}
</body>
</html>
"""
        return html

    def export_to_csv(self, df: pd.DataFrame, filename: str) -> Path:
        """
        Exporta dados para CSV.

        Args:
            df: DataFrame
            filename: Nome do arquivo

        Returns:
            Path do arquivo
        """
        filepath = self.output_dir / filename
        df.to_csv(filepath, index=False, encoding='utf-8')

        logger.info(f"Dados exportados para CSV: {filepath}")
        return filepath


# "Quem não pode fazer o que quer, que faça o que pode." - Terêncio

