"""
Módulo de feature engineering para modelos de ML.
"""
import logging
from typing import List
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Criação e transformação de features para ML."""

    def __init__(self):
        """Inicializa feature engineer."""
        self.label_encoders = {}
        self.scaler = StandardScaler()
        logger.info("Feature Engineer inicializado")

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cria features para modelo de ML.

        Args:
            df: DataFrame limpo

        Returns:
            DataFrame com features adicionais
        """
        logger.info("Criando features")

        df_features = df.copy()

        # Features numéricas básicas
        df_features = self._add_numeric_features(df_features)

        # Features de interação
        df_features = self._add_interaction_features(df_features)

        # Features de agregação
        df_features = self._add_aggregation_features(df_features)

        # Features booleanas
        df_features = self._add_boolean_features(df_features)

        logger.info(f"Features criadas: {df_features.shape[1]} colunas")
        return df_features

    def _add_numeric_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adiciona features numéricas derivadas."""
        df_num = df.copy()

        # Depreciação anual (assumindo valor novo médio)
        df_num['depreciacao_anual'] = df_num['preco'] / (df_num['idade'] + 1)

        # KM por ano
        df_num['km_por_ano'] = df_num['km'] / (df_num['idade'] + 1)

        # Log de valores para reduzir skewness
        df_num['log_preco'] = np.log1p(df_num['preco'])
        df_num['log_km'] = np.log1p(df_num['km'])

        # Raiz quadrada da idade
        df_num['sqrt_idade'] = np.sqrt(df_num['idade'])

        return df_num

    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adiciona features de interação entre variáveis."""
        df_inter = df.copy()

        # Interação idade x km
        df_inter['idade_x_km'] = df_inter['idade'] * df_inter['km']

        # Interação idade x log_km
        df_inter['idade_x_log_km'] = df_inter['idade'] * df_inter['log_km']

        # Razão km/idade (já calculado como km_por_ano)

        return df_inter

    def _add_aggregation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adiciona features baseadas em agregações."""
        df_agg = df.copy()

        # Preço médio por marca
        df_agg['preco_medio_marca'] = df_agg.groupby('marca')['preco'].transform('mean')

        # Desvio do preço em relação à média da marca
        df_agg['preco_desvio_marca'] = df_agg['preco'] - df_agg['preco_medio_marca']
        df_agg['preco_ratio_marca'] = df_agg['preco'] / df_agg['preco_medio_marca']

        # KM médio por marca e ano
        df_agg['km_medio_marca_ano'] = df_agg.groupby(['marca', 'ano'])['km'].transform('mean')

        # Preço médio por combustível
        df_agg['preco_medio_combustivel'] = df_agg.groupby('combustivel')['preco'].transform('mean')

        return df_agg

    def _add_boolean_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adiciona features booleanas."""
        df_bool = df.copy()

        # Carro novo (menos de 3 anos)
        df_bool['is_novo'] = (df_bool['idade'] < 3).astype(int)

        # Baixa quilometragem (menos de 50k)
        df_bool['is_baixa_km'] = (df_bool['km'] < 50000).astype(int)

        # Preço acima da média da marca
        df_bool['is_preco_acima_media'] = (
            df_bool['preco'] > df_bool['preco_medio_marca']
        ).astype(int)

        # Automático
        df_bool['is_automatico'] = (df_bool['cambio'] == 'Automático').astype(int)

        # Flex
        df_bool['is_flex'] = (df_bool['combustivel'] == 'Flex').astype(int)

        return df_bool

    def encode_categorical(
        self,
        df: pd.DataFrame,
        columns: List[str],
        fit: bool = True
    ) -> pd.DataFrame:
        """
        Codifica variáveis categóricas.

        Args:
            df: DataFrame
            columns: Lista de colunas para codificar
            fit: Se True, ajusta encoders. Se False, usa encoders existentes

        Returns:
            DataFrame com colunas codificadas
        """
        df_encoded = df.copy()

        for col in columns:
            if col not in df_encoded.columns:
                logger.warning(f"Coluna {col} não encontrada")
                continue

            if fit:
                # Cria e ajusta novo encoder
                le = LabelEncoder()
                df_encoded[f'{col}_encoded'] = le.fit_transform(
                    df_encoded[col].astype(str)
                )
                self.label_encoders[col] = le
                logger.info(f"Encoder ajustado para {col}")
            else:
                # Usa encoder existente
                if col not in self.label_encoders:
                    logger.warning(f"Encoder não encontrado para {col}")
                    continue

                le = self.label_encoders[col]
                df_encoded[f'{col}_encoded'] = le.transform(
                    df_encoded[col].astype(str)
                )

        return df_encoded

    def create_dummies(
        self,
        df: pd.DataFrame,
        columns: List[str],
        drop_first: bool = True
    ) -> pd.DataFrame:
        """
        Cria variáveis dummy (one-hot encoding).

        Args:
            df: DataFrame
            columns: Colunas para criar dummies
            drop_first: Remove primeira categoria para evitar multicolinearidade

        Returns:
            DataFrame com dummies
        """
        df_dummies = df.copy()

        for col in columns:
            if col not in df_dummies.columns:
                logger.warning(f"Coluna {col} não encontrada")
                continue

            dummies = pd.get_dummies(
                df_dummies[col],
                prefix=col,
                drop_first=drop_first
            )

            df_dummies = pd.concat([df_dummies, dummies], axis=1)
            logger.info(f"Dummies criadas para {col}: {len(dummies.columns)} colunas")

        return df_dummies

    def scale_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        fit: bool = True
    ) -> pd.DataFrame:
        """
        Normaliza features numéricas.

        Args:
            df: DataFrame
            columns: Colunas para normalizar
            fit: Se True, ajusta scaler. Se False, usa scaler existente

        Returns:
            DataFrame com features normalizadas
        """
        df_scaled = df.copy()

        # Filtra apenas colunas que existem
        valid_columns = [col for col in columns if col in df_scaled.columns]

        if not valid_columns:
            logger.warning("Nenhuma coluna válida para normalização")
            return df_scaled

        if fit:
            df_scaled[valid_columns] = self.scaler.fit_transform(
                df_scaled[valid_columns]
            )
            logger.info(f"Scaler ajustado para {len(valid_columns)} colunas")
        else:
            df_scaled[valid_columns] = self.scaler.transform(
                df_scaled[valid_columns]
            )
            logger.info(f"Features normalizadas: {len(valid_columns)} colunas")

        return df_scaled

    def select_features(
        self,
        df: pd.DataFrame,
        target: str = 'preco'
    ) -> List[str]:
        """
        Seleciona features mais relevantes.

        Args:
            df: DataFrame com todas as features
            target: Nome da coluna target

        Returns:
            Lista de nomes de features selecionadas
        """
        # Features numéricas (exceto target)
        numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()

        if target in numeric_features:
            numeric_features.remove(target)

        # Calcula correlação com target
        correlations = df[numeric_features].corrwith(df[target]).abs()

        # Seleciona features com correlação > 0.1
        selected = correlations[correlations > 0.1].sort_values(ascending=False)

        logger.info(f"Features selecionadas: {len(selected)} de {len(numeric_features)}")
        return selected.index.tolist()


# "A mente que se abre a uma nova ideia jamais voltará ao seu tamanho original." - Albert Einstein

