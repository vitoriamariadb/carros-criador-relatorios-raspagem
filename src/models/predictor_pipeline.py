"""
Pipeline completo de predição de preços.
"""
import logging
from pathlib import Path
from typing import Dict, Optional
import pandas as pd
from src.data.cleaner import DataCleaner
from src.data.feature_engineering import FeatureEngineer
from src.models.price_predictor import PricePredictor


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PredictionPipeline:
    """Pipeline completo para predição de preços."""

    def __init__(self, model_type: str = 'random_forest'):
        """
        Inicializa pipeline.

        Args:
            model_type: Tipo do modelo de ML
        """
        self.cleaner = DataCleaner()
        self.feature_engineer = FeatureEngineer()
        self.predictor = PricePredictor(model_type)
        self.categorical_columns = ['marca', 'combustivel', 'cambio', 'cor']
        self.feature_columns = None
        logger.info("Pipeline de predição inicializado")

    def train_pipeline(
        self,
        df_raw: pd.DataFrame,
        target_col: str = 'preco',
        test_size: float = 0.2
    ) -> Dict:
        """
        Treina pipeline completo.

        Args:
            df_raw: DataFrame com dados brutos
            target_col: Nome da coluna target
            test_size: Proporção para teste

        Returns:
            Dicionário com métricas
        """
        logger.info("Iniciando treino do pipeline")

        # Limpa dados
        logger.info("Limpando dados...")
        df_clean = self.cleaner.clean_dataframe(df_raw)

        # Cria features
        logger.info("Criando features...")
        df_features = self.feature_engineer.create_features(df_clean)

        # Codifica categóricas
        logger.info("Codificando variáveis categóricas...")
        df_encoded = self.feature_engineer.encode_categorical(
            df_features,
            self.categorical_columns,
            fit=True
        )

        # Seleciona features para modelo
        features = self._select_model_features(df_encoded, target_col)

        X = df_encoded[features]
        y = df_encoded[target_col]

        # Treina modelo
        logger.info("Treinando modelo...")
        metrics = self.predictor.train(X, y, test_size=test_size)

        # Armazena features utilizadas
        self.feature_columns = features

        logger.info("Pipeline treinado com sucesso")
        return metrics

    def predict(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """
        Faz predições em novos dados.

        Args:
            df_raw: DataFrame com dados brutos

        Returns:
            DataFrame original com coluna de predição
        """
        if not self.predictor.is_trained:
            raise ValueError("Pipeline não treinado")

        logger.info(f"Fazendo predições para {len(df_raw)} registros")

        # Limpa dados
        df_clean = self.cleaner.clean_dataframe(df_raw)

        # Cria features
        df_features = self.feature_engineer.create_features(df_clean)

        # Codifica categóricas
        df_encoded = self.feature_engineer.encode_categorical(
            df_features,
            self.categorical_columns,
            fit=False
        )

        # Seleciona features
        X = df_encoded[self.feature_columns]

        # Prediz
        predictions = self.predictor.predict(X)

        # Adiciona predições ao DataFrame
        df_result = df_clean.copy()
        df_result['preco_predito'] = predictions

        # Calcula diferença se preço real existe
        if 'preco' in df_result.columns:
            df_result['diferenca'] = df_result['preco'] - df_result['preco_predito']
            df_result['diferenca_percentual'] = (
                df_result['diferenca'] / df_result['preco'] * 100
            )

        logger.info("Predições concluídas")
        return df_result

    def predict_single_vehicle(self, vehicle_data: Dict) -> Dict:
        """
        Prediz preço de um único veículo.

        Args:
            vehicle_data: Dicionário com dados do veículo

        Returns:
            Dicionário com predição e detalhes
        """
        if not self.predictor.is_trained:
            raise ValueError("Pipeline não treinado")

        # Converte para DataFrame
        df = pd.DataFrame([vehicle_data])

        # Processa
        df_result = self.predict(df)

        # Extrai resultado
        result = {
            'preco_predito': float(df_result['preco_predito'].iloc[0]),
            'dados_processados': df_result.iloc[0].to_dict()
        }

        return result

    def _select_model_features(
        self,
        df: pd.DataFrame,
        target_col: str
    ) -> list:
        """Seleciona features para o modelo."""
        # Features numéricas básicas
        base_features = [
            'ano', 'km', 'idade', 'km_por_ano',
            'log_km', 'sqrt_idade'
        ]

        # Features categóricas codificadas
        categorical_encoded = [f'{col}_encoded' for col in self.categorical_columns]

        # Features de agregação
        agg_features = [
            'preco_medio_marca',
            'preco_desvio_marca',
            'preco_ratio_marca'
        ]

        # Features booleanas
        bool_features = [
            'is_novo',
            'is_baixa_km',
            'is_automatico',
            'is_flex'
        ]

        # Combina todas
        all_features = (
            base_features +
            categorical_encoded +
            agg_features +
            bool_features
        )

        # Filtra apenas features que existem no DataFrame
        available_features = [f for f in all_features if f in df.columns]

        logger.info(f"Features selecionadas: {len(available_features)}")
        return available_features

    def save(self, directory: str):
        """
        Salva pipeline completo.

        Args:
            directory: Diretório para salvar
        """
        directory_path = Path(directory)
        directory_path.mkdir(parents=True, exist_ok=True)

        # Salva modelo
        model_path = directory_path / 'model.joblib'
        self.predictor.save(str(model_path))

        # Salva configuração
        config = {
            'feature_columns': self.feature_columns,
            'categorical_columns': self.categorical_columns
        }

        import json
        config_path = directory_path / 'pipeline_config.json'
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)

        logger.info(f"Pipeline salvo em {directory}")

    def load(self, directory: str):
        """
        Carrega pipeline salvo.

        Args:
            directory: Diretório do pipeline
        """
        directory_path = Path(directory)

        # Carrega modelo
        model_path = directory_path / 'model.joblib'
        self.predictor.load(str(model_path))

        # Carrega configuração
        import json
        config_path = directory_path / 'pipeline_config.json'
        with open(config_path, 'r') as f:
            config = json.load(f)

        self.feature_columns = config['feature_columns']
        self.categorical_columns = config['categorical_columns']

        logger.info(f"Pipeline carregado de {directory}")


# "A excelência não é um destino, é uma jornada contínua." - Brian Tracy

