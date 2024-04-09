"""
Módulo de modelo de predição de preços.
"""
import logging
import joblib
from pathlib import Path
from typing import Dict, Tuple, Optional
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PricePredictor:
    """Modelo de predição de preços de veículos."""

    def __init__(self, model_type: str = 'random_forest'):
        """
        Inicializa preditor.

        Args:
            model_type: Tipo do modelo ('random_forest', 'gradient_boosting',
                       'linear', 'ridge', 'lasso')
        """
        self.model_type = model_type
        self.model = self._create_model(model_type)
        self.feature_names = None
        self.is_trained = False
        logger.info(f"Preditor inicializado: {model_type}")

    def _create_model(self, model_type: str):
        """Cria modelo baseado no tipo especificado."""
        models = {
            'random_forest': RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'gradient_boosting': GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            ),
            'linear': LinearRegression(),
            'ridge': Ridge(alpha=1.0, random_state=42),
            'lasso': Lasso(alpha=1.0, random_state=42)
        }

        if model_type not in models:
            logger.warning(f"Tipo {model_type} inválido, usando random_forest")
            model_type = 'random_forest'

        return models[model_type]

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict:
        """
        Treina modelo.

        Args:
            X: Features
            y: Target (preço)
            test_size: Proporção para teste
            random_state: Seed para reprodutibilidade

        Returns:
            Dicionário com métricas de avaliação
        """
        logger.info(f"Iniciando treino com {len(X)} amostras")

        # Divide dados
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # Armazena nomes das features
        self.feature_names = X.columns.tolist()

        # Treina modelo
        logger.info("Treinando modelo...")
        self.model.fit(X_train, y_train)
        self.is_trained = True

        # Avalia
        metrics = self._evaluate(X_train, y_train, X_test, y_test)

        logger.info(f"Treino concluído - R²: {metrics['test_r2']:.4f}")
        return metrics

    def _evaluate(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series
    ) -> Dict:
        """Avalia modelo em treino e teste."""
        # Predições
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)

        # Métricas
        metrics = {
            'train_r2': r2_score(y_train, y_train_pred),
            'test_r2': r2_score(y_test, y_test_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_train, y_train_pred)),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
            'train_mae': mean_absolute_error(y_train, y_train_pred),
            'test_mae': mean_absolute_error(y_test, y_test_pred)
        }

        # Cross-validation
        cv_scores = cross_val_score(
            self.model, X_train, y_train, cv=5,
            scoring='r2', n_jobs=-1
        )
        metrics['cv_r2_mean'] = cv_scores.mean()
        metrics['cv_r2_std'] = cv_scores.std()

        return metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Faz predições.

        Args:
            X: Features

        Returns:
            Array com predições
        """
        if not self.is_trained:
            raise ValueError("Modelo não treinado")

        predictions = self.model.predict(X)
        logger.info(f"Predições realizadas: {len(predictions)} amostras")

        return predictions

    def predict_single(self, features: Dict) -> float:
        """
        Prediz preço de um único veículo.

        Args:
            features: Dicionário com features

        Returns:
            Preço predito
        """
        if not self.is_trained:
            raise ValueError("Modelo não treinado")

        # Cria DataFrame com features na ordem correta
        X = pd.DataFrame([features])[self.feature_names]

        prediction = self.model.predict(X)[0]
        return float(prediction)

    def get_feature_importance(self, top_n: int = 10) -> pd.DataFrame:
        """
        Retorna importância das features.

        Args:
            top_n: Número de top features para retornar

        Returns:
            DataFrame com features e importâncias
        """
        if not self.is_trained:
            raise ValueError("Modelo não treinado")

        # Apenas modelos tree-based têm feature_importances_
        if not hasattr(self.model, 'feature_importances_'):
            logger.warning("Modelo não suporta feature importance")
            return pd.DataFrame()

        importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)

        return importance

    def save(self, filepath: str):
        """
        Salva modelo treinado.

        Args:
            filepath: Caminho do arquivo
        """
        if not self.is_trained:
            raise ValueError("Modelo não treinado")

        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'feature_names': self.feature_names
        }

        joblib.dump(model_data, filepath)
        logger.info(f"Modelo salvo: {filepath}")

    def load(self, filepath: str):
        """
        Carrega modelo treinado.

        Args:
            filepath: Caminho do arquivo
        """
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {filepath}")

        model_data = joblib.load(filepath)

        self.model = model_data['model']
        self.model_type = model_data['model_type']
        self.feature_names = model_data['feature_names']
        self.is_trained = True

        logger.info(f"Modelo carregado: {filepath}")


class ModelComparison:
    """Comparação entre múltiplos modelos."""

    def __init__(self):
        """Inicializa comparador."""
        self.results = []
        logger.info("Comparador de modelos inicializado")

    def compare_models(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_types: list = None
    ) -> pd.DataFrame:
        """
        Compara diferentes tipos de modelos.

        Args:
            X: Features
            y: Target
            model_types: Lista de tipos de modelos para comparar

        Returns:
            DataFrame com resultados comparativos
        """
        if model_types is None:
            model_types = ['random_forest', 'gradient_boosting', 'linear', 'ridge']

        logger.info(f"Comparando {len(model_types)} modelos")

        for model_type in model_types:
            logger.info(f"Treinando {model_type}...")

            predictor = PricePredictor(model_type)
            metrics = predictor.train(X, y)

            self.results.append({
                'model': model_type,
                **metrics
            })

        results_df = pd.DataFrame(self.results).sort_values(
            'test_r2', ascending=False
        )

        logger.info("Comparação concluída")
        return results_df


# "O sucesso é a soma de pequenos esforços repetidos dia após dia." - Robert Collier

